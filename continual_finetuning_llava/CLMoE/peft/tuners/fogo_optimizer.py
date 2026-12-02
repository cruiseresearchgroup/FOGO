# =============================================================================
# FOGO for LLaVA-1.5 + LoRA-MoE (continual fine-tuning, paper App. E.3)
# =============================================================================
#
# One codebook per (depth group, module type): shallow / middle / deep layers
# x gate_proj / up_proj / down_proj for the LoRA experts, plus one for the
# multimodal projector when it is trained. Each codebook keeps one random
# projection per row dimension (LoRA-A and LoRA-B have different shapes).
# Codebooks are saved at the end of a task (fogo_codebooks.pt) and loaded at
# the start of the next one. print_codebook_sizes() reports the persistent
# memory (codebooks and frozen centroids, not the momentum buffers).
# =============================================================================

import math
import os
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


# =============================================================================
# Tag / stage inference for LLaVA + LLaMA + LoRA-PEFT names
# =============================================================================

_ATTN_MODULES        = {"q_proj", "k_proj", "v_proj", "o_proj"}
_MLP_MODULES         = {"gate_proj", "up_proj", "down_proj"}
_VISION_MLP_MODULES  = {"fc1", "fc2"}
_VISION_PATH_KEYS    = ("vision_tower", "vision_model")
_MMPROJ_PATH_KEYS    = ("multi_modal_projector", "mm_projector")


def _stable_hash(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def _infer_tag(name: str) -> str:
    """Return the specific module name for codebook separation.

    gate_proj / up_proj / down_proj get individual codebooks because
    their gradient semantics are fundamentally different:
      gate_proj = SwiGLU gating (what to activate)
      up_proj   = expansion (what to amplify)
      down_proj = compression (what to preserve)
    Sharing a codebook mixes these directions → frozen bank protects
    irrelevant directions → weaker CL.
    """
    parts = name.split(".")
    for part in parts:
        if part in _ATTN_MODULES:
            return part          # "q_proj", "k_proj", "v_proj", "o_proj"
        if part in _MLP_MODULES:
            return part          # "gate_proj", "up_proj", "down_proj"
        if part in _VISION_MLP_MODULES:
            return part          # "fc1", "fc2"
    return "other"


def _infer_layer_idx(name: str) -> Optional[int]:
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _infer_layer_group(name: str, n_lm_layers: int, n_vision_layers: int) -> str:
    is_vision = any(k in name for k in _VISION_PATH_KEYS)
    is_mmproj = any(k in name for k in _MMPROJ_PATH_KEYS)
    if is_mmproj:
        return "mmproj"
    if is_vision:
        idx = _infer_layer_idx(name)
        if idx is None:
            return "vision.other"
        third = max(1, n_vision_layers // 3)
        if idx < third:        return "vision.shallow"
        if idx < 2 * third:    return "vision.middle"
        return "vision.deep"
    idx = _infer_layer_idx(name)
    if idx is None:
        return "lm.other"
    third = max(1, n_lm_layers // 3)
    if idx < third:            return "lm.shallow"
    if idx < 2 * third:        return "lm.middle"
    return "lm.deep"


def _stage_key(name: str, n_lm_layers: int, n_vision_layers: int) -> str:
    group = _infer_layer_group(name, n_lm_layers, n_vision_layers)
    tag   = _infer_tag(name)
    if group == "mmproj" or tag == "other" or group.endswith(".other"):
        return group
    return f"{group}.{tag}"


# =============================================================================
# Score / selection helpers (drift-aware freezing)
# =============================================================================

def _normalise(x: Tensor, eps: float = 1e-8) -> Tensor:
    x = x.float()
    x = x - x.min()
    return x / (x.max() + eps)


def _drift_aware_scores(
    c: Tensor, N: Tensor, c_start: Optional[Tensor],
    usage_w: float, uniqueness_w: float, drift_w: float,
    eps: float = 1e-8,
) -> Tensor:
    c_norm = c / (c.norm(dim=-1, keepdim=True) + eps)

    usage = N.float() / (N.float().sum() + eps)
    usage = _normalise(usage, eps)

    sim = c_norm @ c_norm.T
    sim = sim.clone()
    sim.fill_diagonal_(-2.0)
    nearest    = sim.max(dim=-1).values.clamp(-1.0, 1.0)
    uniqueness = _normalise((1.0 - nearest) / 2.0, eps)

    importance = usage * (uniqueness_w * uniqueness).clamp_min(0.0)
    if c_start is None:
        drift = torch.zeros_like(importance)
    else:
        c0    = c_start / (c_start.norm(dim=-1, keepdim=True) + eps)
        drift = _normalise((c_norm - c0).norm(dim=-1).float(), eps)

    return (usage_w * importance + drift_w * drift).clamp_min(0.0)


def _select_diverse_topk(
    c: Tensor, scores: Tensor, k: int,
    diversity_threshold: float = 0.85, eps: float = 1e-8,
) -> Tensor:
    C = c.size(0)
    k = min(k, C)
    if k <= 0:
        return torch.empty(0, device=c.device, dtype=torch.long)
    c_norm = c / (c.norm(dim=-1, keepdim=True) + eps)
    ranked = torch.argsort(scores, descending=True).tolist()

    selected: List[int] = []
    for idx in ranked:
        if not selected:
            selected.append(idx)
        else:
            sel_t   = torch.tensor(selected, device=c.device, dtype=torch.long)
            max_sim = (c_norm[idx:idx+1] @ c_norm[sel_t].T).abs().max().item()
            if max_sim <= diversity_threshold:
                selected.append(idx)
        if len(selected) == k:
            break
    if len(selected) < k:
        chosen = set(selected)
        for idx in ranked:
            if idx not in chosen:
                selected.append(idx)
            if len(selected) == k:
                break
    return torch.tensor(selected, device=c.device, dtype=torch.long)


# =============================================================================
# Math primitives
# =============================================================================

def _newtonschulz5(G: Tensor, steps: int) -> Tensor:
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + (B @ X)
    if transposed:
        X = X.mT
    return X


def _make_rademacher(row_dim: int, proj_dim: int, seed: int,
                     device, dtype: torch.dtype = torch.float16) -> Tensor:
    Pi = torch.empty(row_dim, proj_dim, device=device, dtype=dtype)
    gen = torch.Generator(device=device); gen.manual_seed(int(seed))
    Pi.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0).mul_(1.0 / math.sqrt(proj_dim))
    return Pi


# =============================================================================
# State dataclasses
# =============================================================================

@dataclass
class FrozenCentroidSet:
    task_id:    int
    centroids:  Tensor       # (K_τ, d) unit-norm
    importance: Tensor       # (K_τ,)


@dataclass
class ProjectionState:
    """Shape-specific Pi + cached (I + 2λM)⁻¹."""
    Pi:         Tensor
    inv_I_2lM:  Tensor
    row_dim:    int
    d:          int


@dataclass
class CodebookState:
    """Stage-shared semantic memory."""
    c:                Tensor                       # (C, d) unit-norm centroids
    S:                Tensor                       # (C, d) EMA sum
    N:                Tensor                       # (C,)   EMA count
    u_ema:            float = 0.0
    total_resets:     int   = 0
    last_decor_shift: float = 0.0
    resets_this_step: int   = 0
    r_bar:            float = 0.0
    frozen_bank:      List[FrozenCentroidSet] = field(default_factory=list)
    frozen_basis_Q:   Optional[Tensor] = None
    c_start:          Optional[Tensor] = None


# =============================================================================
# Core FOGO math
# =============================================================================

def _slerp_blend(o_s: Tensor, o_f: Tensor, xi: float, eps: float) -> Tensor:
    bar_s  = o_s / (o_s.norm(dim=-1, keepdim=True) + eps)
    bar_f  = o_f / (o_f.norm(dim=-1, keepdim=True) + eps)
    cos_sf = (bar_f * bar_s).sum(-1, keepdim=True).clamp(-1 + eps, 1 - eps)
    theta  = torch.acos(cos_sf)
    xi_eff = (xi * (1.0 + cos_sf)).clamp(0.0, 1.0)
    xi_t   = xi_eff * theta
    perp   = bar_f - cos_sf * bar_s
    perp_n = perp.norm(dim=-1, keepdim=True)
    u      = torch.where(perp_n > 1e-3, perp / (perp_n + eps), torch.zeros_like(perp))
    return o_s.norm(dim=-1, keepdim=True) * (torch.cos(xi_t) * bar_s + torch.sin(xi_t) * u)


def _kmeans_assign_inplace(q: Tensor, c: Tensor,
                            m_j_out: Tensor, s_j_out: Tensor) -> Tensor:
    assign = (q @ c.T).argmax(dim=-1)
    m_j_out.scatter_add_(0, assign, torch.ones_like(assign, dtype=q.dtype))
    s_j_out.scatter_add_(0, assign.unsqueeze(1).expand_as(q), q)
    return assign


def _apply_decorrelation(tilde_c: Tensor, c_prev: Tensor,
                          lambda_c: float, top_r: int, eps: float) -> Tuple[Tensor, float]:
    if lambda_c == 0.0 or top_r == 0:
        return tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps), 0.0
    C, d = tilde_c.shape
    tilde_n = tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps)
    sim = tilde_n @ c_prev.T
    sim.fill_diagonal_(0.0)
    r = min(top_r, C - 1)
    if r <= 0:
        return tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps), 0.0
    _, topr_idx = sim.abs().topk(r, dim=-1)
    sim_topr = sim.gather(1, topr_idx)
    c_topr   = c_prev[topr_idx.reshape(-1)].reshape(C, r, d)
    r_j      = (sim_topr.unsqueeze(-1) * c_topr).sum(dim=1)
    shifted  = tilde_c - lambda_c * r_j
    c_new    = shifted / (shifted.norm(dim=-1, keepdim=True) + eps)
    return c_new, (lambda_c * r_j).norm(dim=-1).mean().item()


def _angular_band_filter(
    z: Tensor, q: Tensor, c: Tensor,
    epsilon_st: float, gamma_hi: float,
    gamma_st_min: float, gamma_st_max: float,
    lambda_hi: float, beta_r: float, kappa: float,
    r_bar_prev: float, tau_plus: float, tau_minus: float, eps: float,
) -> Tuple[Tensor, float, float]:
    cos       = q @ c.T
    hi_mask   = cos > epsilon_st
    conf_mask = cos < -epsilon_st

    hi_logits  = cos.masked_fill(~hi_mask, -1e9)
    hi_weights = torch.softmax(hi_logits * tau_plus, dim=-1) * hi_mask.float()
    dot   = z @ c.T
    z_hi  = (hi_weights * dot) @ c

    conf_logits  = (-cos).masked_fill(~conf_mask, -1e9)
    conf_weights = torch.softmax(conf_logits * tau_minus, dim=-1) * conf_mask.float()
    z_conf = (conf_weights * dot) @ c

    z_norm = z.norm(dim=-1)
    r_i = (z_conf.norm(dim=-1) + lambda_hi * z_hi.norm(dim=-1)) / (z_norm + eps)
    r_t = r_i.mean().item()
    r_bar_new  = beta_r * r_bar_prev + (1.0 - beta_r) * r_t
    gamma_st_t = gamma_st_min + (gamma_st_max - gamma_st_min) * (r_bar_new / (r_bar_new + kappa))
    z_tilde    = z - gamma_hi * z_hi - gamma_st_t * z_conf
    return z_tilde, r_bar_new, gamma_st_t


def _long_term_protect(
    z_tilde: Tensor,
    frozen_bank: List[FrozenCentroidSet],
    epsilon_lt: float, gamma_lt: float, eps: float,
) -> Tensor:
    if not frozen_bank or gamma_lt == 0.0:
        return z_tilde
    all_c   = torch.cat([fs.centroids  for fs in frozen_bank], dim=0)
    all_imp = torch.cat([fs.importance for fs in frozen_bank], dim=0)
    q_tilde = z_tilde / (z_tilde.norm(dim=-1, keepdim=True) + eps)
    cos_lt      = q_tilde @ all_c.T
    active_mask = cos_lt.abs() > epsilon_lt
    dot_zt_c    = z_tilde @ all_c.T
    w           = active_mask.float() * all_imp.unsqueeze(0)
    P_z         = (w * dot_zt_c) @ all_c
    return z_tilde - gamma_lt * P_z


def _proxlift(O_s: Tensor, o_s: Tensor, z_bar: Tensor,
              Pi: Tensor, inv_I_2lM: Tensor, lam: float) -> Tensor:
    delta = z_bar - o_s
    u = (2.0 * lam) * (delta @ inv_I_2lM)
    return O_s + u @ Pi.T


def _adamw_update(p: Tensor, g: Tensor, st: dict,
                  lr: float, wd: float,
                  b1: float = 0.9, b2: float = 0.999, ae: float = 1e-8) -> None:
    if "exp_avg" not in st:
        st["exp_avg"]    = torch.zeros_like(g)
        st["exp_avg_sq"] = torch.zeros_like(g)
        st["adam_step"]  = 0
    st["adam_step"] += 1
    t = st["adam_step"]
    p.mul_(1.0 - lr * wd)
    st["exp_avg"].mul_(b1).add_(g, alpha=1.0 - b1)
    st["exp_avg_sq"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
    bc1 = 1.0 - b1 ** t
    bc2 = 1.0 - b2 ** t
    denom = (st["exp_avg_sq"].sqrt() / math.sqrt(bc2)).add_(ae)
    p.addcdiv_(st["exp_avg"], denom, value=-(lr / bc1))


# =============================================================================
# Default per-stage freeze quotas
# =============================================================================

DEFAULT_STAGE_FREEZE_QUOTAS: Dict[str, int] = {
    # ── Language model: per-module codebooks ──
    # Deeper layers = more task-specific → higher quota.
    # gate_proj = most task-sensitive (gating decisions change per task).
    "lm.shallow.gate_proj": 2,
    "lm.shallow.up_proj":   2,
    "lm.shallow.down_proj": 2,
    "lm.middle.gate_proj":  3,
    "lm.middle.up_proj":    2,
    "lm.middle.down_proj":  2,
    "lm.deep.gate_proj":    4,
    "lm.deep.up_proj":      3,
    "lm.deep.down_proj":    3,
    # ── Attention (if LoRA applied to attn) ──
    "lm.shallow.q_proj": 2,  "lm.shallow.k_proj": 2,
    "lm.shallow.v_proj": 2,  "lm.shallow.o_proj": 2,
    "lm.middle.q_proj":  2,  "lm.middle.k_proj":  2,
    "lm.middle.v_proj":  2,  "lm.middle.o_proj":  2,
    "lm.deep.q_proj":    3,  "lm.deep.k_proj":    3,
    "lm.deep.v_proj":    3,  "lm.deep.o_proj":    3,
    "lm.other":          1,
    # ── Multimodal projector ──
    "mmproj":            3,
    # ── Vision tower (prefix match for any vision.*.*_proj) ──
    "vision.shallow":    2,
    "vision.middle":     2,
    "vision.deep":       3,
    "vision.other":      1,
}
# Frozen centroids per task: shallow 2+2+2 = 6, middle 3+2+2 = 7, deep
# 4+3+3 = 10, i.e. 23 over the nine LoRA codebooks, plus 3 for the multimodal
# projector when it is trained (26 in total).


# =============================================================================
# Optimizer
# =============================================================================

class FOGOForLLaVA(torch.optim.Optimizer):

    def __init__(
        self,
        params,
        lr:                    float = 2e-4,
        weight_decay:          float = 0.01,
        min_fogo_dim:          int   = 32,
        momentum_slow:         float = 0.96,
        momentum_fast:         float = 0.16,
        ns_steps_slow:         int   = 5,
        ns_steps_fast:         int   = 4,
        codebook_size:         int   = 48,
        proj_dim:              int   = 128,
        stage_shared_proj_dim: int   = 128,
        projection_seed:       int   = 21,
        projection_dtype:      torch.dtype = torch.float16,
        beta_ema:              float = 0.96,
        reset_threshold:       float = 0.1,
        reset_freq:            int   = 6,
        epsilon_st:            float = 0.20,
        gamma_hi:              float = 0.01,
        gamma_st_min:          float = 0.15,
        gamma_st_max:          float = 0.45,
        lambda_hi:             float = 0.10,
        beta_r:                float = 0.95,
        kappa:                 float = 0.15,
        tau_plus:              float = 1.0,
        tau_minus:             float = 1.0,
        epsilon_lt:            float = 0.05,
        gamma_lt:              float = 1.0,
        K_frz:                 int   = 16,
        stage_freeze_quotas:   Optional[Dict[str, int]] = None,
        lambda_c:              float = 0.04,
        top_r:                 int   = 8,
        lambda_prox:           float = 0.8,
        xi:                    float = 0.25,
        sigma:                 float = 0.2, #update scale
        eps:                   float = 1e-6,
        adam_beta1:            float = 0.9,
        adam_beta2:            float = 0.999,
        adam_eps:              float = 1e-8,
        cb_usage_weight:       float = 0.5,
        cb_uniqueness_weight:  float = 1.0,
        cb_drift_weight:       float = 1.0,
        cb_diversity_threshold:float = 0.85,
        n_lm_layers:           int   = 32,
        n_vision_layers:       int   = 24,
        log_every:             int   = 50,
    ):
        defaults = dict(
            lr=lr, weight_decay=weight_decay, min_fogo_dim=min_fogo_dim,
            momentum_slow=momentum_slow, momentum_fast=momentum_fast,
            ns_steps_slow=ns_steps_slow, ns_steps_fast=ns_steps_fast,
            codebook_size=codebook_size, proj_dim=proj_dim,
            stage_shared_proj_dim=stage_shared_proj_dim,
            projection_seed=projection_seed, beta_ema=beta_ema,
            reset_threshold=reset_threshold, reset_freq=reset_freq,
            epsilon_st=epsilon_st, gamma_hi=gamma_hi,
            gamma_st_min=gamma_st_min, gamma_st_max=gamma_st_max,
            lambda_hi=lambda_hi, beta_r=beta_r, kappa=kappa,
            tau_plus=tau_plus, tau_minus=tau_minus,
            epsilon_lt=epsilon_lt, gamma_lt=gamma_lt, K_frz=K_frz,
            lambda_c=lambda_c, top_r=top_r,
            lambda_prox=lambda_prox,
            xi=xi, sigma=sigma, eps=eps,
            adam_beta1=adam_beta1, adam_beta2=adam_beta2, adam_eps=adam_eps,
            cb_usage_weight=cb_usage_weight,
            cb_uniqueness_weight=cb_uniqueness_weight,
            cb_drift_weight=cb_drift_weight,
            cb_diversity_threshold=cb_diversity_threshold,
        )
        super().__init__(params, defaults)

        self._codebooks:         Dict[Tuple, CodebookState]   = {}
        self._projections:       Dict[Tuple, ProjectionState] = {}
        self._param_id_to_stage: Dict[int, str]               = {}
        self._step_count   = 0
        self._task_counter = 0
        self._log_every    = int(log_every)
        self._n_lm_layers     = int(n_lm_layers)
        self._n_vision_layers = int(n_vision_layers)
        self.projection_dtype = projection_dtype

        if stage_freeze_quotas is None:
            stage_freeze_quotas = dict(DEFAULT_STAGE_FREEZE_QUOTAS)
        self.stage_freeze_quotas = stage_freeze_quotas

        self.step_metrics: dict = {}

    # ── tag registration ─────────────────────────────────────────────────

    def register_param_tags(self, model) -> None:
        trainable = {id(p) for g in self.param_groups for p in g["params"]}
        stage_counts: Dict[str, int] = {}
        for name, p in model.named_parameters():
            if id(p) not in trainable:
                continue
            key = _stage_key(name, self._n_lm_layers, self._n_vision_layers)
            self._param_id_to_stage[id(p)] = key
            stage_counts[key] = stage_counts.get(key, 0) + 1

        print("\n  FOGO-LLaVA — stage registration:")
        for k in sorted(stage_counts):
            print(f"    {k:<26}: {stage_counts[k]:5d} params")
        print()

    def _stage_of(self, p: Tensor) -> str:
        return self._param_id_to_stage.get(id(p), "lm.other")

    def _use_fogo(self, g: Tensor, group: dict) -> bool:
        if g.ndim < 2:
            return False
        g2d = g.view(g.size(0), -1)
        return min(g2d.size(0), g2d.size(1)) >= int(group["min_fogo_dim"])

    # ── codebook + projection factory ────────────────────────────────────

    def _get_codebook_and_proj(
        self, row_dim: int, group: dict, device, stage_key: str,
    ) -> Tuple[Tuple, CodebookState, ProjectionState]:
        C = int(group["codebook_size"])
        d = min(int(row_dim),
                int(group["stage_shared_proj_dim"]),
                int(group["proj_dim"]))
        if d <= 0:
            raise RuntimeError(f"Invalid d={d} stage={stage_key} row_dim={row_dim}")

        # ── Adaptive codebook size ──
        # In d-dimensional space, you can have at most d orthogonal directions.
        # Having C >> d centroids causes pathological overlap:
        #   - r_bar explodes (0.6+) because every update hits many centroids
        #   - decorrelation fights a losing battle
        #   - angular-band filter cuts too much gradient
        # Cap C to a sensible multiple of d.
        C = min(C, max(8, 4 * d))  # e.g. d=4 → C=min(C,16); d=128 → C=min(C,512), so C=48 is unchanged

        cb_key = (stage_key, d, C)
        if cb_key not in self._codebooks:
            c = torch.randn(C, d, device=device, dtype=torch.float32)
            c = c / (c.norm(dim=-1, keepdim=True) + 1e-8)
            self._codebooks[cb_key] = CodebookState(
                c=c, S=c.clone(),
                N=torch.ones(C, device=device, dtype=torch.float32),
            )

        lam = float(group["lambda_prox"])
        proj_key = (stage_key, int(row_dim), int(d), float(lam))
        if proj_key not in self._projections:
            seed = (int(group["projection_seed"])
                    + 1000003 * row_dim + 1009 * d + 17 * C
                    + _stable_hash(f"{stage_key}|row={row_dim}|d={d}"))
            Pi = _make_rademacher(int(row_dim), int(d), int(seed),
                                   device, dtype=self.projection_dtype)
            Pi_f = Pi.to(torch.float32)
            M = Pi_f.T @ Pi_f
            I = torch.eye(d, device=device, dtype=torch.float32)
            inv_I_2lM = torch.linalg.inv(I + 2.0 * lam * M)
            self._projections[proj_key] = ProjectionState(
                Pi=Pi, inv_I_2lM=inv_I_2lM, row_dim=int(row_dim), d=int(d),
            )

        return cb_key, self._codebooks[cb_key], self._projections[proj_key]

    def _stage_quota(self, stage_key: str, default_k: int) -> int:
        if stage_key in self.stage_freeze_quotas:
            return int(self.stage_freeze_quotas[stage_key])
        for prefix, k in self.stage_freeze_quotas.items():
            if stage_key.startswith(prefix):
                return int(k)
        return int(default_k)

    # ══════════════════════════════════════════════════════════════════════
    # print_codebook_sizes: persistent memory only
    # ══════════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def print_codebook_sizes(self, header: str = "") -> Dict[str, float]:
        """
        Print persistent codebook memory breakdown.
        Does NOT count momentum (B_slow, B_fast) — those are transient,
        reset every task via set_task().
        """
        def _mb(t: Tensor) -> float:
            return t.nelement() * t.element_size() / (1024 ** 2)

        mem = {
            "centroids_mb": 0.0,
            "ema_buffers_mb": 0.0,
            "frozen_bank_mb": 0.0,
            "frozen_basis_Q_mb": 0.0,
            "c_start_mb": 0.0,
            "projections_mb": 0.0,
        }
        n_frozen_centroids = 0
        task_ids_seen = set()

        for cb_key, cb in self._codebooks.items():
            mem["centroids_mb"] += _mb(cb.c)
            mem["ema_buffers_mb"] += _mb(cb.S) + _mb(cb.N)
            if cb.c_start is not None:
                mem["c_start_mb"] += _mb(cb.c_start)
            if cb.frozen_basis_Q is not None:
                mem["frozen_basis_Q_mb"] += _mb(cb.frozen_basis_Q)
            for fs in cb.frozen_bank:
                mem["frozen_bank_mb"] += _mb(fs.centroids) + _mb(fs.importance)
                n_frozen_centroids += fs.centroids.size(0)
                task_ids_seen.add(fs.task_id)

        for ps in self._projections.values():
            mem["projections_mb"] += _mb(ps.Pi) + _mb(ps.inv_I_2lM)

        total = sum(mem.values())

        sep = "─" * 72
        print(f"\n{sep}")
        if header:
            print(f"  {header}")
        print(f"  FOGO Codebook Sizes — task={self._task_counter}  "
              f"codebooks={len(self._codebooks)}  "
              f"projections={len(self._projections)}")
        print(sep)
        print(f"  {'Component':<28} {'Size (MB)':>10}   {'Detail'}")
        print(f"  {'─'*28} {'─'*10}   {'─'*28}")
        print(f"  {'Active centroids (c)':<28} {mem['centroids_mb']:>10.4f}   "
              f"{len(self._codebooks)} codebooks")
        print(f"  {'EMA buffers (S + N)':<28} {mem['ema_buffers_mb']:>10.4f}   "
              f"running stats")
        print(f"  {'Frozen bank':<28} {mem['frozen_bank_mb']:>10.4f}   "
              f"{n_frozen_centroids} centroids from {len(task_ids_seen)} task(s)")
        print(f"  {'Frozen basis Q':<28} {mem['frozen_basis_Q_mb']:>10.4f}   "
              f"QR decomposition")
        print(f"  {'Task snapshot (c_start)':<28} {mem['c_start_mb']:>10.4f}   "
              f"{'active' if mem['c_start_mb'] > 0 else 'cleared'}")
        print(f"  {'Projections (Pi + inv)':<28} {mem['projections_mb']:>10.4f}   "
              f"{len(self._projections)} matrices")
        print(f"  {'─'*28} {'─'*10}")
        print(f"  {'TOTAL PERSISTENT':<28} {total:>10.4f} MB")
        print(f"  (momentum B_slow/B_fast NOT counted — reset per task)")
        print(sep + "\n")

        return mem

    # ══════════════════════════════════════════════════════════════════════
    # set_task: prints codebook sizes before the transition
    # ══════════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def set_task(self, task_id: int) -> None:
        """Call when starting a new task. Prints sizes, then resets ALL momenta."""
        # ── Print codebook state BEFORE transitioning ──
        if self._codebooks:
            self.print_codebook_sizes(
                header=f"Before task transition: task {self._task_counter} -> {task_id}"
            )

        self._task_counter = int(task_id)

        # ── Reset ALL transient momentum (NOT codebooks, NOT frozen bank) ──
        # This covers both FOGO params (B, B_fast) and AdamW fallback params
        # (exp_avg, exp_avg_sq, adam_step).
        n_fogo_reset = 0
        n_adamw_reset = 0
        for g in self.param_groups:
            for p in g["params"]:
                st = self.state[p]
                # FOGO dual-stream momentum
                if "B" in st:
                    st.pop("B")
                    n_fogo_reset += 1
                st.pop("B_fast", None)
                # AdamW fallback momentum — MUST also reset for clean task boundary
                if "exp_avg" in st:
                    st.pop("exp_avg")
                    st.pop("exp_avg_sq", None)
                    st.pop("adam_step", None)
                    n_adamw_reset += 1

        # Reset per-codebook adaptive state
        for cb in self._codebooks.values():
            cb.r_bar = 0.0

        n_frozen = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank)
                        for cb in self._codebooks.values())
        print(f"[FOGO-LLaVA] set_task({task_id})  "
              f"frozen_total={n_frozen}  "
              f"fogo_momentum_reset={n_fogo_reset}  "
              f"adamw_momentum_reset={n_adamw_reset}")

    @torch.no_grad()
    def begin_task_snapshot(self) -> None:
        for cb in self._codebooks.values():
            cb.c_start = cb.c.clone().detach()

    # ══════════════════════════════════════════════════════════════════════
    # freeze_task_centroids: prints sizes after freezing
    # ══════════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def freeze_task_centroids(self, K_frz: Optional[int] = None) -> None:
        g0      = self.param_groups[0]
        K_def   = int(K_frz if K_frz is not None else g0.get("K_frz", 16))
        u_w     = float(g0.get("cb_usage_weight",      0.5))
        un_w    = float(g0.get("cb_uniqueness_weight", 1.0))
        d_w     = float(g0.get("cb_drift_weight",      1.0))
        div_thr = float(g0.get("cb_diversity_threshold", 0.85))

        per_stage: Dict[str, int] = {}
        for cb_key, cb in self._codebooks.items():
            stage_key, d, C = cb_key
            k = min(self._stage_quota(stage_key, K_def), C)
            if k <= 0:
                cb.c_start = None
                self._refresh_frozen_basis(cb, d)
                continue

            scores = _drift_aware_scores(
                cb.c, cb.N, cb.c_start,
                usage_w=u_w, uniqueness_w=un_w, drift_w=d_w,
            )
            topk_idx = _select_diverse_topk(cb.c, scores, k, div_thr)
            if topk_idx.numel() == 0:
                cb.c_start = None
                continue

            importance = scores[topk_idx]
            if importance.sum() <= 1e-8 or not torch.isfinite(importance).all():
                importance = torch.ones_like(importance) / max(importance.numel(), 1)
            else:
                importance = importance / (importance.sum() + 1e-8)

            frozen_c = cb.c[topk_idx].clone().detach()
            frozen_c = frozen_c / (frozen_c.norm(dim=-1, keepdim=True) + 1e-8)
            cb.frozen_bank.append(FrozenCentroidSet(
                task_id=self._task_counter,
                centroids=frozen_c,
                importance=importance.clone().detach(),
            ))
            cb.c_start = None
            per_stage[stage_key] = per_stage.get(stage_key, 0) + k
            self._refresh_frozen_basis(cb, d)

        total = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank)
                    for cb in self._codebooks.values())
        for cb_key, cb in self._codebooks.items():
            stage_key, d, _ = cb_key
            if cb.frozen_basis_Q is not None and cb.frozen_basis_Q.shape[1] >= int(0.7 * d):
                print(f"[FOGO-LLaVA] WARNING stage={stage_key} d={d} "
                      f"frozen_rank={cb.frozen_basis_Q.shape[1]} >= 0.7*d "
                      f"— subspace nearly saturated.")
        print(f"[FOGO-LLaVA] task {self._task_counter} froze: {per_stage}  "
              f"total_frozen={total}")

        # ── Print sizes AFTER freezing ──
        self.print_codebook_sizes(
            header=f"After freeze — task {self._task_counter}"
        )

    @staticmethod
    def _refresh_frozen_basis(cb: CodebookState, d: int) -> None:
        if not cb.frozen_bank:
            cb.frozen_basis_Q = None
            return
        all_c = torch.cat([fs.centroids for fs in cb.frozen_bank], dim=0).float()
        Q, _ = torch.linalg.qr(all_c.T)
        cb.frozen_basis_Q = Q.to(cb.c.dtype).contiguous()

    # ── dead-centroid reseed ─────────────────────────────────────────────

    @torch.no_grad()
    def _reseed_dead(self, cb: CodebookState, dead_idx: Tensor,
                      d: int, z_pool: List[Tensor], device) -> int:
        n_dead = int(dead_idx.numel())
        if n_dead == 0:
            return 0
        Q = cb.frozen_basis_Q
        do_project = Q is not None and Q.shape[1] < int(0.7 * d)

        n_filled = 0
        if z_pool:
            pool   = torch.cat(z_pool, dim=0)
            perm   = torch.randperm(pool.size(0), device=pool.device)
            n_pick = min(n_dead, pool.size(0))
            if n_pick > 0:
                seeds = pool[perm[:n_pick]].to(cb.c.dtype)
                if do_project:
                    seeds = seeds - (seeds @ Q) @ Q.T
                seeds = seeds / (seeds.norm(dim=-1, keepdim=True).clamp_min(1e-8))
                cb.c[dead_idx[:n_pick]] = seeds
                cb.S[dead_idx[:n_pick]] = seeds
                cb.N[dead_idx[:n_pick]] = 1.0
                n_filled = n_pick
        if n_filled < n_dead:
            rem = dead_idx[n_filled:]
            seeds = torch.randn(rem.numel(), d, device=device, dtype=cb.c.dtype)
            if do_project:
                seeds = seeds - (seeds @ Q) @ Q.T
            seeds = seeds / (seeds.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            cb.c[rem] = seeds
            cb.S[rem] = seeds
            cb.N[rem] = 1.0
        return n_dead

    # ── per-param phase 1 ────────────────────────────────────────────────

    def _process_fogo_phase1(
        self, p: Tensor, g: Tensor, group: dict, stage_key: str,
        m_j_out: Tensor, s_j_out: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        eps = float(group["eps"])
        lam = float(group["lambda_prox"])
        G   = g.float()
        st  = self.state[p]

        if "B" not in st:
            st["B"]      = torch.zeros_like(G)
            st["B_fast"] = torch.zeros_like(G)
        st["B"].mul_(float(group["momentum_slow"])).add_(G)
        st["B_fast"].mul_(float(group["momentum_fast"])).add_(G)
        O_s = _newtonschulz5(st["B"],      int(group["ns_steps_slow"])).float()
        O_f = _newtonschulz5(st["B_fast"], int(group["ns_steps_fast"])).float()

        # ── Always project along the LARGER dimension ──
        # For (4096, 4) gradient (MoE expert LoRA B):
        #   Old: 4096 rows in 4D → d=4 codebook → pathological
        #   New: transpose → 4 rows in 4096D → project to d=128 → healthy
        #
        # For (128, 4096) gradient (LoRA A):
        #   Old: 128 rows in 4096D → d=128 → fine
        #   New: no transpose needed → same as before
        #
        # Semantically: for LoRA B (out_features, rank), each column is a
        # "mode" of the update. Protecting these modes across tasks is more
        # meaningful than protecting 4096 row-vectors in 4D.
        m, n = O_s.shape
        if m > n:
            # Tall matrix: transpose to work with columns as rows in high-d space
            O_s_w = O_s.T           # (n, m) — n rows in m-dimensional space
            O_f_w = O_f.T
            work_row_dim = m        # project from m-dim
            work_transposed = True
        else:
            O_s_w = O_s             # (m, n) — m rows in n-dimensional space
            O_f_w = O_f
            work_row_dim = n
            work_transposed = False

        cb_key, cb, proj = self._get_codebook_and_proj(
            work_row_dim, group, p.device, stage_key)
        Pi = proj.Pi.to(torch.float32)

        # 2. project + SLERP (in high-d space)
        o_s = O_s_w @ Pi
        o_f = O_f_w @ Pi
        z   = _slerp_blend(o_s, o_f, xi=float(group["xi"]), eps=eps)
        q   = z / (z.norm(dim=-1, keepdim=True) + eps)

        # 3. accumulate codebook stats
        _kmeans_assign_inplace(q, cb.c, m_j_out, s_j_out)

        # 4. short-term band filter (now always in high-d space → healthy)
        z_tilde, r_bar_new, _ = _angular_band_filter(
            z=z, q=q, c=cb.c,
            epsilon_st  =float(group["epsilon_st"]),
            gamma_hi    =float(group["gamma_hi"]),
            gamma_st_min=float(group["gamma_st_min"]),
            gamma_st_max=float(group["gamma_st_max"]),
            lambda_hi   =float(group["lambda_hi"]),
            beta_r      =float(group["beta_r"]),
            kappa       =float(group["kappa"]),
            r_bar_prev  =cb.r_bar,
            tau_plus    =float(group["tau_plus"]),
            tau_minus   =float(group["tau_minus"]),
            eps         =eps,
        )
        cb.r_bar = r_bar_new

        # 5. long-term protection
        z_bar = _long_term_protect(
            z_tilde, cb.frozen_bank,
            epsilon_lt=float(group["epsilon_lt"]),
            gamma_lt  =float(group["gamma_lt"]),
            eps       =eps,
        )

        # 6. proxlift (in working space)
        hat_O_w = _proxlift(O_s_w, o_s, z_bar, Pi, proj.inv_I_2lM, lam)

        # 7. transpose back if needed
        hat_O = hat_O_w.T if work_transposed else hat_O_w

        return hat_O, q

    # ── phase 2: flush codebook ──────────────────────────────────────────

    def _flush_codebook_updates(self, cb_accum: Dict[Tuple, dict]) -> None:
        for key, acc in cb_accum.items():
            cb  = self._codebooks[key]
            d   = key[1]
            eps = acc["eps"]

            eff_beta = min(acc["beta_ema"], 1.0 - 1.0 / (self._step_count + 1))
            cb.S.mul_(eff_beta).add_(acc["s_j"], alpha=1.0 - eff_beta)
            cb.N.mul_(eff_beta).add_(acc["m_j"], alpha=1.0 - eff_beta)

            tilde_c = cb.S / (cb.N[:, None] + eps)
            c_new, decor_shift = _apply_decorrelation(
                tilde_c, cb.c, acc["lambda_c"], acc["top_r"], eps)
            cb.c.copy_(c_new)
            cb.last_decor_shift = decor_shift

            u_t      = (acc["m_j"] > 0).float().mean().item()
            u_beta   = min(0.99, 1.0 - 1.0 / (self._step_count + 1))
            cb.u_ema = u_beta * cb.u_ema + (1.0 - u_beta) * u_t

            n_dead = 0
            if self._step_count % acc["reset_freq"] == 0:
                dead = cb.N < acc["reset_threshold"]
                if dead.any():
                    dead_idx = dead.nonzero(as_tuple=True)[0]
                    n_dead = self._reseed_dead(cb, dead_idx, d,
                                                acc.get("z_units", []),
                                                cb.c.device)
            cb.total_resets    += n_dead
            cb.resets_this_step = n_dead

    # ── main step ────────────────────────────────────────────────────────

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1
        cb_accum: Dict[Tuple, dict] = {}
        n_fogo = n_adamw = 0

        for group in self.param_groups:
            lr  = float(group["lr"])
            wd  = float(group["weight_decay"])
            sig = float(group["sigma"])
            b1  = float(group["adam_beta1"])
            b2  = float(group["adam_beta2"])
            ae  = float(group["adam_eps"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None or not self._use_fogo(p.grad, group):
                    continue
                stage_key = self._stage_of(p)
                g2d = p.grad.view(p.grad.size(0), -1)
                # Always project along max dimension (matches _process_fogo_phase1)
                work_row_dim = max(g2d.shape[0], g2d.shape[1])
                cb_key, _, _ = self._get_codebook_and_proj(
                    work_row_dim, group, p.device, stage_key)
                if cb_key not in cb_accum:
                    _, d_sz, C_sz = cb_key
                    cb_accum[cb_key] = {
                        "m_j":     torch.zeros(C_sz,           device=p.device, dtype=torch.float32),
                        "s_j":     torch.zeros(C_sz, d_sz,     device=p.device, dtype=torch.float32),
                        "z_units": [],
                        "beta_ema":        float(group["beta_ema"]),
                        "eps":             eps,
                        "lambda_c":        float(group["lambda_c"]),
                        "top_r":           int(group["top_r"]),
                        "reset_threshold": float(group["reset_threshold"]),
                        "reset_freq":      int(group["reset_freq"]),
                    }

            for p in group["params"]:
                if p.grad is None:
                    continue
                g  = p.grad
                st = self.state[p]
                stage_key = self._stage_of(p)

                if self._use_fogo(g, group):
                    n_fogo += 1
                    orig = g.shape
                    g2d  = g.view(g.size(0), -1) if g.ndim > 2 else g
                    work_row_dim = max(g2d.shape[0], g2d.shape[1])
                    cb_key, _, _ = self._get_codebook_and_proj(
                        work_row_dim, group, p.device, stage_key)
                    acc = cb_accum[cb_key]

                    hat_O, q = self._process_fogo_phase1(
                        p, g2d, group, stage_key,
                        m_j_out=acc["m_j"], s_j_out=acc["s_j"],
                    )
                    acc["z_units"].append(q.detach())
                    if g.ndim > 2:
                        hat_O = hat_O.view(orig)

                    p.mul_(1.0 - lr * wd)
                    hat_O_2d = hat_O.view(hat_O.size(0), -1)
                    m, n = hat_O_2d.shape
                    gamma_t = sig * math.sqrt(float(m * n)) / (hat_O_2d.norm().clamp_min(eps))
                    p.add_(hat_O.to(p.dtype), alpha=-(lr * gamma_t))

                else:
                    n_adamw += 1
                    _adamw_update(p, g, st, lr=lr, wd=wd, b1=b1, b2=b2, ae=ae)

        if cb_accum:
            self._flush_codebook_updates(cb_accum)

        if self._log_every and self._step_count % self._log_every == 0:
            n_frozen = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank)
                            for cb in self._codebooks.values())
            print(f"[FOGO-LLaVA] step={self._step_count}  "
                  f"task={self._task_counter}  "
                  f"fogo/adamw={n_fogo}/{n_adamw}  "
                  f"codebooks={len(self._codebooks)}  "
                  f"proj={len(self._projections)}  "
                  f"frozen={n_frozen}")
        return loss

    # ── routing summary ──────────────────────────────────────────────────

    def print_routing_summary(self, model) -> None:
        g0           = self.param_groups[0]
        min_fogo_dim = int(g0["min_fogo_dim"])
        C            = int(g0["codebook_size"])
        d_max        = int(g0["proj_dim"])
        sd_max       = int(g0["stage_shared_proj_dim"])

        print(f"\n{'─'*92}")
        print(f"  FOGO-LLaVA routing  min_fogo_dim={min_fogo_dim}  C={C}  "
              f"d=min(row, {sd_max}, {d_max})  eps_st={float(g0['epsilon_st'])}  "
              f"eps_lt={float(g0['epsilon_lt'])}  gam_lt={float(g0['gamma_lt'])}  "
              f"sigma={float(g0['sigma'])}")
        print(f"{'─'*92}")

        cb_preview: Dict[Tuple[str, int], List[str]] = defaultdict(list)
        trainable = {id(p) for g in self.param_groups for p in g["params"]}
        n_fogo = n_adam = 0
        for name, p in model.named_parameters():
            if id(p) not in trainable:
                continue
            stage = _stage_key(name, self._n_lm_layers, self._n_vision_layers)
            if p.ndim >= 2:
                g2d = p.view(p.size(0), -1)
                ok  = min(g2d.size(0), g2d.size(1)) >= min_fogo_dim
            else:
                ok = False
            if ok:
                n_fogo += 1
                row_dim = max(g2d.shape[0], g2d.shape[1])
                d = min(row_dim, sd_max, d_max)
                cb_preview[(stage, d)].append(name.split(".")[-2])
            else:
                n_adam += 1

        print(f"  Trainable: FOGO={n_fogo}  AdamW={n_adam}")
        print(f"  Codebooks (one per (stage,d) — shared by all matching tensors):")
        for (stage, d), names in sorted(cb_preview.items()):
            uniq = sorted(set(names))
            quota = self._stage_quota(stage, int(g0.get("K_frz", 16)))
            print(f"    stage={stage:<22} d={d:<4} C={C}  freeze_quota={quota:<3}  "
                  f"modules={','.join(uniq)}")
        print(f"{'─'*92}\n")

    # ── codebook state inspection ────────────────────────────────────────

    @torch.no_grad()
    def print_codebook_state(self, verbose: bool = False) -> None:
        n_cb     = len(self._codebooks)
        n_proj   = len(self._projections)
        g0       = self.param_groups[0]
        rst_thr  = float(g0["reset_threshold"])
        eps      = float(g0["eps"])

        n_frozen_total = sum(
            sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            for cb in self._codebooks.values()
        )

        sep = "━" * 110
        print(f"\n{sep}")
        print(f"  FOGO-LLaVA Codebook State"
              f"   step={self._step_count}"
              f"   task={self._task_counter}"
              f"   codebooks={n_cb}"
              f"   projections={n_proj}"
              f"   frozen_total={n_frozen_total}")
        print(sep)
        print(f"  {'stage':<22} {'d':>4} {'C':>3} "
              f"{'alive':>7} {'u_ema':>6} {'N_mean':>7} {'N_cv':>6} "
              f"{'r_bar':>6} {'decor':>6} {'resets':>7} {'frozen':>7} {'rank/d':>10}")
        print(f"  {'─'*22} {'─'*4} {'─'*3} {'─'*7} {'─'*6} {'─'*7} "
              f"{'─'*6} {'─'*6} {'─'*6} {'─'*7} {'─'*7} {'─'*10}")

        def _safe(v, fmt="6.3f"):
            try:
                if v != v or v in (float("inf"), float("-inf")):
                    return f"{'nan':>{int(fmt.split('.')[0])}}"
                return f"{v:{fmt}}"
            except (TypeError, ValueError):
                return f"{'?':>{int(fmt.split('.')[0])}}"

        for cb_key in sorted(self._codebooks.keys(), key=lambda x: (x[0], -x[1])):
            cb = self._codebooks[cb_key]
            stage_key, d, C = cb_key
            alive  = int((cb.N > rst_thr).sum().item())
            N_mean = cb.N.mean().item()
            N_std  = cb.N.std().item()
            N_cv   = N_std / (N_mean + eps)
            n_frz  = sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            rank   = cb.frozen_basis_Q.shape[1] if cb.frozen_basis_Q is not None else 0
            sat    = " !!!" if rank >= int(0.7 * d) and rank > 0 else ""
            alive_s = f"{alive}/{C}"
            rank_s  = f"{rank}/{d}"
            print(f"  {stage_key:<22} {d:>4} {C:>3} "
                  f"{alive_s:>7} {_safe(cb.u_ema)} {_safe(N_mean,'7.2f')} "
                  f"{_safe(N_cv)} {_safe(cb.r_bar)} {_safe(cb.last_decor_shift)} "
                  f"{cb.total_resets:>7} {n_frz:>7} {rank_s:>10}{sat}")

        if verbose and n_frozen_total > 0:
            print(f"  Per-task frozen-bank totals:")
            per_task: Dict[int, int] = {}
            for cb in self._codebooks.values():
                for fs in cb.frozen_bank:
                    per_task[fs.task_id] = per_task.get(fs.task_id, 0) + fs.centroids.size(0)
            for task_id in sorted(per_task.keys()):
                print(f"    task {task_id}: {per_task[task_id]} centroids")

        print(sep + "\n")

    @torch.no_grad()
    def get_codebook_stats(self) -> Dict[str, dict]:
        """Flat dict for wandb / tensorboard logging."""
        g0      = self.param_groups[0]
        rst_thr = float(g0["reset_threshold"])
        eps     = float(g0["eps"])
        out: Dict[str, dict] = {}
        for cb_key, cb in self._codebooks.items():
            stage_key, d, C = cb_key
            tag = f"{stage_key}/d{d}"
            alive  = int((cb.N > rst_thr).sum().item())
            N_mean = cb.N.mean().item()
            N_std  = cb.N.std().item()
            n_frz  = sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            rank   = cb.frozen_basis_Q.shape[1] if cb.frozen_basis_Q is not None else 0
            out[tag] = {
                "d": d, "C": C,
                "alive": alive,
                "utilisation": alive / max(C, 1),
                "u_ema": float(cb.u_ema),
                "N_mean": float(N_mean),
                "N_cv": float(N_std / (N_mean + eps)),
                "r_bar": float(cb.r_bar),
                "decor_shift": float(cb.last_decor_shift),
                "resets_total": int(cb.total_resets),
                "n_frozen": int(n_frz),
                "frozen_basis_rank": int(rank),
                "frozen_saturation": float(rank) / max(d, 1),
                "n_tasks_in_bank": len(cb.frozen_bank),
            }
        return out

    # ── codebook serialisation ───────────────────────────────────────────

    def codebook_state_dict(self) -> Dict:
        return {
            "codebooks":           self._codebooks,
            "projections":         self._projections,
            "task_counter":        self._task_counter,
            "stage_freeze_quotas": self.stage_freeze_quotas,
        }

    def load_codebook_state_dict(self, state: Dict) -> None:
        if isinstance(state, dict) and "codebooks" in state:
            self._codebooks    = state["codebooks"]
            self._projections  = state.get("projections", {})
            self._task_counter = state.get("task_counter", self._task_counter)
            if "stage_freeze_quotas" in state:
                self.stage_freeze_quotas = state["stage_freeze_quotas"]
        else:
            self._codebooks = state

    def save_codebooks(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.codebook_state_dict(), path)
        total = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank)
                    for cb in self._codebooks.values())
        print(f"[FOGO-LLaVA] Saved codebooks to {path}  "
              f"(task={self._task_counter}, frozen_total={total})")

    def load_codebooks(self, path: str) -> None:
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.load_codebook_state_dict(state)
        device = None
        for g in self.param_groups:
            for p in g["params"]:
                if p.is_cuda:
                    device = p.device
                    break
            if device is not None:
                break
        if device is None and torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        if device is not None:
            for cb in self._codebooks.values():
                cb.c = cb.c.to(device)
                cb.S = cb.S.to(device)
                cb.N = cb.N.to(device)
                if cb.frozen_basis_Q is not None:
                    cb.frozen_basis_Q = cb.frozen_basis_Q.to(device)
                if cb.c_start is not None:
                    cb.c_start = cb.c_start.to(device)
                for fs in cb.frozen_bank:
                    fs.centroids = fs.centroids.to(device)
                    fs.importance = fs.importance.to(device)
            for ps in self._projections.values():
                ps.Pi = ps.Pi.to(device)
                ps.inv_I_2lM = ps.inv_I_2lM.to(device)
        total = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank)
                    for cb in self._codebooks.values())
        print(f"[FOGO-LLaVA] Loaded codebooks from {path}  "
              f"(task={self._task_counter}, frozen_total={total})")

        # ── Print loaded codebook sizes ──
        self.print_codebook_sizes(header=f"Loaded from {path}")


# =============================================================================
# Backward-compat aliases
# =============================================================================

FOGOForHF      = FOGOForLLaVA
FOGOOptimizer  = FOGOForLLaVA


# =============================================================================
# Convenience factory
# =============================================================================

def get_fogo_optimizer_for_llava(
    model,
    lr:                  float = 2e-4,
    weight_decay:        float = 0.01,
    n_lm_layers:         int   = 32,
    n_vision_layers:     int   = 24,
    task_id:             int   = 0,
    codebook_state_dict: Optional[Dict] = None,
    print_routing:       bool  = True,
    **fogo_kwargs,
) -> FOGOForLLaVA:
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("get_fogo_optimizer_for_llava: no trainable params.")

    opt = FOGOForLLaVA(
        trainable,
        lr=lr, weight_decay=weight_decay,
        n_lm_layers=n_lm_layers, n_vision_layers=n_vision_layers,
        **fogo_kwargs,
    )
    opt.register_param_tags(model)
    if codebook_state_dict is not None:
        opt.load_codebook_state_dict(codebook_state_dict)
    opt._task_counter = int(task_id)

    n_total = sum(p.numel() for p in trainable)
    print(f"[FOGO-LLaVA] Built optimizer over {len(trainable)} tensors "
          f"({n_total:,} params), task_id={task_id}")
    if print_routing:
        opt.print_routing_summary(model)
    return opt