import math
import time
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


# =============================================================================
# Utilities
# =============================================================================

def _stable_layer_hash(layer_key: str) -> int:
    h = hashlib.md5(layer_key.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def _normalise_score(x: Tensor, eps: float = 1e-8) -> Tensor:
    x = x.float()
    x = x - x.min()
    return x / (x.max() + eps)


def _count_param_stats(params):
    n_tensors = len(params)
    n_params = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    return n_tensors, n_params, trainable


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

    selected = []
    for idx in ranked:
        if not selected:
            selected.append(idx)
        else:
            sel = torch.tensor(selected, device=c.device, dtype=torch.long)
            max_sim = (c_norm[idx:idx + 1] @ c_norm[sel].T).abs().max().item()
            if max_sim <= diversity_threshold:
                selected.append(idx)
        if len(selected) == k:
            break

    if len(selected) < k:
        selected_set = set(selected)
        for idx in ranked:
            if idx not in selected_set:
                selected.append(idx)
            if len(selected) == k:
                break

    return torch.tensor(selected, device=c.device, dtype=torch.long)


def _centroid_freeze_scores(
    c: Tensor,
    N: Tensor,
    c_start: Optional[Tensor] = None,
    strategy: str = "importance",
    usage_weight: float = 1.0,
    uniqueness_weight: float = 1.0,
    drift_weight: float = 1.0,
    old_score: Optional[Tensor] = None,
    old_weight: float = 2.0,
    eps: float = 1e-8,
) -> Tensor:
    c_norm = c / (c.norm(dim=-1, keepdim=True) + eps)

    usage = _normalise_score(N.float() / (N.float().sum() + eps), eps)

    sim = (c_norm @ c_norm.T).clone()
    sim.fill_diagonal_(-2.0)
    nearest = sim.max(dim=-1).values.clamp(-1.0, 1.0)
    uniqueness = _normalise_score((1.0 - nearest) / 2.0, eps)

    base_importance = usage * uniqueness

    if c_start is None:
        drift = torch.zeros_like(base_importance)
    else:
        c0 = c_start / (c_start.norm(dim=-1, keepdim=True) + eps)
        drift = _normalise_score((c_norm - c0).norm(dim=-1).float(), eps)

    if old_score is None:
        old = torch.zeros_like(base_importance)
    else:
        old = _normalise_score(old_score.to(c.device).float(), eps)

    if strategy == "importance":
        score = base_importance
    elif strategy == "drift":
        score = drift if c_start is not None else base_importance
    elif strategy == "hybrid":
        score = (
            usage_weight * base_importance
            + uniqueness_weight * uniqueness
            + drift_weight * drift
        )
    elif strategy == "old_sensitive":
        score = (
            usage_weight * base_importance
            + uniqueness_weight * uniqueness
            + drift_weight * drift
            + old_weight * old
        )
    else:
        raise ValueError(f"Unknown strategy={strategy!r}")

    return score.clamp_min(0.0)

# =============================================================================
# Newton-Schulz and projection
# =============================================================================

def zeropower_via_newtonschulz5(G: Tensor, steps: int) -> Tensor:
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + (B @ X)
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def make_rademacher_projection(
    row_dim: int, proj_dim: int, seed: int, device,
    dtype: torch.dtype = torch.float16,
) -> Tensor:
    Pi = torch.empty(row_dim, proj_dim, device=device, dtype=dtype)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    Pi.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0).mul_(1.0 / math.sqrt(proj_dim))
    return Pi


# =============================================================================
# States — codebook is STAGE-shared, projection is SHAPE-specific
# =============================================================================

@dataclass
class FrozenCentroidSet:
    task_id: int
    centroids: Tensor
    importance: Tensor
    replay_alignment: Optional[Tensor] = None   # per-centroid replay coverage [k]


@dataclass
class CodebookState:
    c: Tensor
    S: Tensor
    N: Tensor
    u_ema: float = 0.0
    total_resets: int = 0
    frozen_bank: List[FrozenCentroidSet] = field(default_factory=list)
    r_bar: float = 0.0
    c_start: Optional[Tensor] = None
    old_score: Optional[Tensor] = None
    lt_scale: float = 1.0        # spectral-radius normaliser, see _lt_spectral_scale
    # ── Second-order long-term memory (lt_grad_cov) ──────────────────────
    # act_cov accumulates Psi_t = rho * Psi_{t-1} + sum_i z_tilde_i z_tilde_i^T
    # over the current task (reset at every task boundary); lt_Q is the
    # orthonormal basis [d, r] grown at task boundaries from the top
    # eigenvectors of the residual of Psi. Protection is the hard projection
    # (I - Q Q^T), i.e. Theorem 4 with Omega = Q Q^T and gamma = 1.
    act_cov: Optional[Tensor] = None
    act_n: float = 0.0
    lt_Q: Optional[Tensor] = None


@dataclass
class ProjectionState:
    Pi: Optional[Tensor]            # None <=> identity projection (d == row_dim)
    inv_I_2lM: Optional[Tensor]     # None under identity
    row_dim: int
    d: int
    lam: float = 1.0

    @property
    def is_identity(self) -> bool:
        return self.Pi is None

    def fwd(self, X: Tensor) -> Tensor:
        """X [*, row_dim] -> projected [*, d] (no-op under identity)."""
        return X if self.Pi is None else X @ self.Pi.to(torch.float32)


# =============================================================================
# Core FOGO helpers
# =============================================================================

def _slerp_blend(o_s: Tensor, o_f: Tensor, xi: float, eps: float) -> Tensor:
    bar_s = o_s / (o_s.norm(dim=-1, keepdim=True) + eps)
    bar_f = o_f / (o_f.norm(dim=-1, keepdim=True) + eps)
    cos_sf = (bar_f * bar_s).sum(dim=-1, keepdim=True).clamp(-1 + eps, 1 - eps)
    theta = torch.acos(cos_sf)
    xi_eff = (xi * (1.0 + cos_sf)).clamp(0.0, 1.0)
    xi_t = xi_eff * theta
    perp = bar_f - cos_sf * bar_s
    perp_n = perp.norm(dim=-1, keepdim=True)
    u = torch.where(perp_n > 1e-3, perp / (perp_n + eps), torch.zeros_like(perp))
    return o_s.norm(dim=-1, keepdim=True) * (torch.cos(xi_t) * bar_s + torch.sin(xi_t) * u)


def _kmeans_assign_stats(o: Tensor, c: Tensor, m_j_out: Tensor, s_j_out: Tensor) -> Tensor:
    eps = 1e-8
    o = torch.nan_to_num(o.float(), nan=0.0, posinf=0.0, neginf=0.0)
    c = torch.nan_to_num(c.float(), nan=0.0, posinf=0.0, neginf=0.0)
    c = c / (c.norm(dim=-1, keepdim=True) + eps)
    C = c.size(0)
    assign = (o @ c.T).argmax(dim=-1).long().clamp_(0, C - 1)
    m_j_out.scatter_add_(0, assign, torch.ones_like(assign, dtype=m_j_out.dtype))
    s_j_out.scatter_add_(0, assign.unsqueeze(1).expand(-1, o.size(1)), o.to(s_j_out.dtype))
    return assign


def _apply_decorrelation(
    tilde_c: Tensor, c_prev: Tensor,
    lambda_c: float, top_r: int, eps: float,
) -> Tuple[Tensor, float]:
    tilde_c = torch.nan_to_num(tilde_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
    c_prev = torch.nan_to_num(c_prev.float(), nan=0.0, posinf=0.0, neginf=0.0)
    c_prev = c_prev / (c_prev.norm(dim=-1, keepdim=True) + eps)

    if lambda_c == 0.0 or top_r == 0:
        raw = tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps)
        return torch.nan_to_num(raw, nan=0.0) / (raw.norm(dim=-1, keepdim=True) + eps), 0.0

    C, d = tilde_c.shape
    tilde_n = torch.nan_to_num(tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps), nan=0.0)
    sim = torch.nan_to_num(tilde_n @ c_prev.T, nan=0.0)
    sim.fill_diagonal_(0.0)
    r = min(top_r, C - 1)
    if r <= 0:
        raw = tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps)
        return torch.nan_to_num(raw, nan=0.0) / (raw.norm(dim=-1, keepdim=True) + eps), 0.0

    _, topr_idx = sim.abs().topk(r, dim=-1)
    sim_topr = sim.gather(1, topr_idx)
    c_topr = c_prev[topr_idx.reshape(-1)].reshape(C, r, d)
    r_j = (sim_topr.unsqueeze(-1) * c_topr).sum(dim=1)
    shifted = tilde_c - lambda_c * r_j
    c_new = shifted / (shifted.norm(dim=-1, keepdim=True) + eps)
    c_new = torch.nan_to_num(c_new, nan=0.0) / (c_new.norm(dim=-1, keepdim=True) + eps)
    return c_new, (lambda_c * r_j).norm(dim=-1).mean().item()


def _angular_band_filter(
    z, q, c, epsilon_st, gamma_hi, gamma_st_min, gamma_st_max,
    lambda_hi, beta_r, kappa, r_bar_prev, tau_plus, tau_minus,
    eps, collect_metrics=False,
):
    metrics = {} if collect_metrics else None
    C = c.size(0)
    cos = q @ c.T
    hi_mask = cos > epsilon_st
    conf_mask = cos < -epsilon_st

    hi_logits = cos.masked_fill(~hi_mask, -1e9)
    hi_weights = torch.softmax(hi_logits * tau_plus, dim=-1) * hi_mask.float()
    dot = z @ c.T
    z_hi = (hi_weights * dot) @ c

    conf_logits = (-cos).masked_fill(~conf_mask, -1e9)
    conf_weights = torch.softmax(conf_logits * tau_minus, dim=-1) * conf_mask.float()
    z_conf = (conf_weights * dot) @ c

    z_norm = z.norm(dim=-1)
    r_i = (z_conf.norm(dim=-1) + lambda_hi * z_hi.norm(dim=-1)) / (z_norm + eps)
    r_t = r_i.mean().item()
    r_bar_new = beta_r * r_bar_prev + (1.0 - beta_r) * r_t
    gamma_st_t = gamma_st_min + (gamma_st_max - gamma_st_min) * (r_bar_new / (r_bar_new + kappa))
    z_tilde = z - gamma_hi * z_hi - gamma_st_t * z_conf

    if collect_metrics:
        safe_mask = cos.abs() <= epsilon_st
        z_tilde_norm = z_tilde.norm(dim=-1)
        cos_z_zt = ((z / (z_norm.unsqueeze(-1) + eps)) * (z_tilde / (z_tilde_norm.unsqueeze(-1) + eps))).sum(dim=-1)
        metrics.update({
            "band/frac_hi": hi_mask.float().sum(dim=-1).mean().item() / C,
            "band/frac_conf": conf_mask.float().sum(dim=-1).mean().item() / C,
            "band/frac_safe": safe_mask.float().sum(dim=-1).mean().item() / C,
            "band/r_bar": r_bar_new, "band/gamma_st_t": gamma_st_t,
            "band/deflation_ratio": (z_tilde_norm / (z_norm + eps)).mean().item(),
            "band/cos_z_ztilde_mean": cos_z_zt.mean().item(),
        })
    return z_tilde, r_bar_new, gamma_st_t, metrics


def _lt_spectral_scale(frozen_bank, target_radius: float = 1.0, eps: float = 1e-8) -> float:
    """Rescale factor s so that lambda_max(s * W) == target_radius, where
           W = sum_j w_j c_j c_j^T   (the long-term protection operator).

    The update along an eigendirection of W is multiplied by 1 - gamma*lambda.
    Neither 'sum = 1' nor 'max = 1' weight normalisation controls lambda_max:
      * sum = 1 over K near-orthogonal directions gives lambda ~ 1/K, so the
        protection is numerically inert (deflation of a fraction of a percent);
      * max = 1 gives lambda ~ 1 only while the frozen directions stay nearly
        orthogonal -- duplicates stack additively and push lambda above 1,
        at which point gamma = 1 REVERSES the update instead of removing it.
    Normalising lambda_max directly is the invariant that actually matters and
    is independent of K, d, the task count and the duplication level.

    lambda_max(W) equals lambda_max of the K x K weighted Gram matrix
    diag(sqrt(w)) A A^T diag(sqrt(w)), which is cheap because K is small and
    the frozen bank only changes at task boundaries.
    """
    if not frozen_bank:
        return 1.0
    A = torch.cat([fs.centroids for fs in frozen_bank], dim=0).float()
    w = torch.cat([fs.importance for fs in frozen_bank], dim=0).float().clamp_min(0.0)
    A = A / (A.norm(dim=-1, keepdim=True) + eps)
    sw = w.sqrt()
    G = (sw[:, None] * A) @ (sw[:, None] * A).T
    G = 0.5 * (G + G.T)
    try:
        lam = torch.linalg.eigvalsh(G).max().clamp_min(eps).item()
    except Exception:
        lam = float(w.sum())                     # trace bound, always valid
    return float(target_radius) / lam


def _long_term_protect(
    z_tilde, frozen_bank, epsilon_lt, gamma_lt, eps,
    collect_metrics=False,
    replay_enable=False, replay_batch_size=8, replay_strength=0.05,
    replay_rho=5.0, replay_trigger_only=False, replay_min_cos=0.0,
    gamma_lt_pos=0.15,
    max_active_frozen=48,
    safe_gamma=True,
    importance_scale=1.0,
):
    metrics = {} if collect_metrics else None
    if not frozen_bank:
        if collect_metrics:
            metrics.update({"lt/n_frozen_total": 0, "lt/deflation_ratio": 1.0,
                            "lt/protection_norm": 0.0})
        return z_tilde, metrics

    all_centroids = torch.cat([fs.centroids for fs in frozen_bank], dim=0)
    all_importance = torch.cat([fs.importance for fs in frozen_bank], dim=0)
    K_total_raw = all_centroids.size(0)

    # ── Replay coverage ───────────────────────────────────────────────
    replay_parts = []
    for fs in frozen_bank:
        if fs.replay_alignment is not None:
            replay_parts.append(fs.replay_alignment)
        else:
            replay_parts.append(torch.zeros(fs.centroids.size(0),
                                device=fs.centroids.device))
    all_replay = torch.cat(replay_parts, dim=0)
    replay_max = all_replay.max()
    has_replay_info = replay_max > eps
    if has_replay_info:
        replay_cover = (all_replay / (replay_max + eps)).clamp(0, 1)
    else:
        replay_cover = torch.zeros_like(all_replay)

    # ── Subsample frozen centroids if exceeding budget ────────────────
    max_active = int(max_active_frozen) if max_active_frozen > 0 else 0
    if max_active > 0 and K_total_raw > max_active:
        probs = all_importance / (all_importance.sum() + eps)
        idx = torch.multinomial(probs, max_active, replacement=False)
        all_centroids = all_centroids[idx]
        all_importance = all_importance[idx]
        replay_cover = replay_cover[idx]
        K_total = max_active
    else:
        K_total = K_total_raw

    # ── STABILITY FIX: renormalise UNCONDITIONALLY ────────────────────
    # `importance` sums to 1 *per task*, so the concatenated weights sum
    # to T and the protection operator
    #       z_bar = (I - gamma * W) z,   W = sum_j w_j c_j c_j^T
    # has trace(W) = T, i.e. its spectral radius grows linearly with the
    # number of tasks.  Once gamma * lambda_max > 1 the update REVERSES
    # sign along the dominant protected direction — the optimizer starts
    # climbing the current task's loss instead of descending it.
    #
    # Previously this renormalisation lived inside the subsample branch
    # above, so it only fired when K_total_raw > max_active_frozen.  The
    # classifier codebook (8 frozen/task x 5 tasks = 40 < 48) never took
    # that branch and was the only codebook with an unbounded operator —
    # which is exactly where the sporadic collapses came from.
    #
    # With sum_j w_j = 1 and unit-norm centroids, lambda_max(W) <= 1, so
    # gamma <= 1 is sufficient for the update to never reverse.
    all_importance = all_importance * float(importance_scale)

    if safe_gamma:
        gamma_lt = min(float(gamma_lt), 1.0)
        gamma_lt_pos = min(float(gamma_lt_pos), 1.0)

    # ── Cosine similarities ───────────────────────────────────────────
    z_tilde_norm = z_tilde.norm(dim=-1, keepdim=True)
    q_tilde = z_tilde / (z_tilde_norm + eps)
    cos_lt = q_tilde @ all_centroids.T                             # [m, K_total]
    dot_zt_c = z_tilde @ all_centroids.T

    # ── Anti-aligned: full protection (gradient damages old) ──────────
    anti_mask = (cos_lt < -epsilon_lt).float()
    w_anti = anti_mask * all_importance.unsqueeze(0)
    P_anti = (w_anti * dot_zt_c) @ all_centroids

    # ── Aligned: adaptive suppress ────────────────────────────────────
    align_mask = (cos_lt > epsilon_lt).float()

    if has_replay_info:
        # ── Per-step adaptive: measure how much current gradient
        #    overlaps with replay-covered directions ───────────────
        #
        # replay_cover[j] = static fingerprint: "replay cares about c_j"
        # cos_lt[i,j]     = per-step signal: "current grad row i aligns with c_j"
        #
        # Multiply them: high product = current gradient energy in
        # directions replay already protects
        #
        # replay_energy = ΣΣ |cos_lt[i,j]| * replay_cover[j]
        # total_energy  = ΣΣ |cos_lt[i,j]|  (all frozen directions)
        # coverage      = replay_energy / total_energy  ∈ [0, 1]

        aligned_cos = (align_mask * cos_lt.abs())                  # [m, K]
        replay_energy = (aligned_cos * replay_cover.unsqueeze(0)).sum()
        total_energy  = aligned_cos.sum()
        coverage = (replay_energy / (total_energy + eps)).clamp(0, 1)

        # coverage ≈ 1: gradient agrees with replay → consensus → suppress less
        # coverage ≈ 0: gradient deviates from replay → task overwrite → suppress more
        adaptive_gamma_pos = gamma_lt_pos * (1.0 - coverage)

        # Per-centroid modulation on top:
        # Even within aligned centroids, suppress less for replay-covered ones
        align_weight = (1.0 - replay_cover).unsqueeze(0)           # [1, K]
        w_align = align_mask * all_importance.unsqueeze(0) * align_weight
    else:
        # No replay info → uniform suppress at gamma_lt_pos
        adaptive_gamma_pos = gamma_lt_pos
        w_align = align_mask * all_importance.unsqueeze(0)

    P_align = (w_align * dot_zt_c) @ all_centroids

    z_bar = z_tilde - gamma_lt * P_anti - adaptive_gamma_pos * P_align

    # ── Optional orthogonal replay (unchanged) ────────────────────────
    z_rep = torch.zeros_like(z_tilde)
    if replay_enable and replay_strength > 0.0 and replay_batch_size > 0:
        k_rep = min(int(replay_batch_size), K_total)
        probs = all_importance.clamp_min(1e-8)
        probs = probs / probs.sum()
        sample_idx = torch.multinomial(probs, num_samples=k_rep, replacement=False)
        c_rep = all_centroids[sample_idx]
        imp_rep = all_importance[sample_idx]

        if replay_trigger_only:
            trigger_mask = cos_lt.abs().max(dim=-1).values > max(epsilon_lt, replay_min_cos)
        else:
            trigger_mask = torch.ones(z_tilde.size(0), device=z_tilde.device, dtype=torch.bool)

        cos_rep = q_tilde @ c_rep.T
        a = torch.softmax(replay_rho * (imp_rep.unsqueeze(0) * cos_rep.abs()), dim=-1)
        z_rep_raw = (a * (z_tilde @ c_rep.T)) @ c_rep
        z_ref = z_bar / (z_bar.norm(dim=-1, keepdim=True) + eps)
        z_rep = (z_rep_raw - (z_rep_raw * z_ref).sum(dim=-1, keepdim=True) * z_ref) * trigger_mask.unsqueeze(-1).float()

    # Replay blending applies only when replay is enabled; otherwise z_final = z_bar.
    if replay_enable and replay_strength > 0.0:
        z_final = (1.0 - replay_strength) * z_bar + replay_strength * z_rep
    else:
        z_final = z_bar

    if collect_metrics:
        n_anti = anti_mask.sum(dim=-1)
        n_align = align_mask.sum(dim=-1)
        z_bar_norm = z_bar.norm(dim=-1)
        cov_val = coverage.item() if has_replay_info else 0.0
        agp_val = adaptive_gamma_pos.item() if isinstance(adaptive_gamma_pos, Tensor) else adaptive_gamma_pos
        cos_zt_zbar = ((z_tilde / (z_tilde_norm + eps))
                       * (z_bar / (z_bar_norm.unsqueeze(-1) + eps))).sum(dim=-1)
        metrics.update({
            # >0 means the LT term flipped the update direction: the
            # spectral radius guard has been violated somewhere.
            "lt/frac_reversed": (cos_zt_zbar < 0).float().mean().item(),
            "lt/importance_sum": all_importance.sum().item(),
            "lt/n_frozen_total": K_total_raw,
            "lt/n_frozen_active": K_total,
            "lt/n_frozen_tasks": float(len(frozen_bank)),
            "lt/n_anti_mean": n_anti.mean().item(),
            "lt/n_align_mean": n_align.mean().item(),
            "lt/frac_anti": n_anti.mean().item() / max(K_total, 1),
            "lt/frac_align": n_align.mean().item() / max(K_total, 1),
            "lt/protection_norm_anti": P_anti.norm(dim=-1).mean().item(),
            "lt/protection_norm_align": P_align.norm(dim=-1).mean().item(),
            "lt/deflation_ratio": (z_bar_norm / (z_tilde_norm.squeeze(-1) + eps)).mean().item(),
            "lt/gamma_lt": gamma_lt,
            "lt/gamma_lt_pos": agp_val,
            "lt/replay_coverage": cov_val,
            "lt/epsilon_lt": epsilon_lt,
        })
    return z_final, metrics


def _unproject(O_s, o_s, z_bar, proj):
    """Proximal lift back to the row space:
        hat_O = O_s + 2*lam * (z_bar - o_s) @ inv(I + 2*lam*Pi^T Pi) @ Pi^T.
    Under the identity projection Pi^T Pi = I, so the lift collapses to
        hat_O = O_s + (2*lam / (1 + 2*lam)) * (z_bar - o_s)."""
    delta = z_bar - o_s
    lam = float(proj.lam)
    if proj.is_identity:
        return O_s + (2.0 * lam / (1.0 + 2.0 * lam)) * delta
    u = (2.0 * lam) * (delta @ proj.inv_I_2lM)
    return O_s + u @ proj.Pi.to(torch.float32).T


# =============================================================================
# Stage key mapping for ResNet18
# =============================================================================

def _resnet18_stage_key(name: str) -> str:
    if name.startswith("stem"):
        return "backbone.stem"
    for i in range(1, 5):
        if name.startswith(f"layer{i}"):
            return f"backbone.layer{i}"
    return "backbone.other"


# =============================================================================
# Param grouping
# =============================================================================

def get_fogo_param_groups_resnet18(model):
    backbone_fogo_params, head_fogo_params, adam_params = [], [], []
    backbone_pmt, backbone_plk = {}, {}
    head_pmt, head_plk = {}, {}

    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            backbone_fogo_params.append(p)
            mt = 1 if (p.ndim == 4 and p.size(2) == 1 and p.size(3) == 1) else (1 if p.ndim == 2 else 0)
            backbone_pmt[id(p)] = mt
            # ── FIX #1: STAGE-shared key instead of per-layer key ──
            backbone_plk[id(p)] = _resnet18_stage_key(name)
        else:
            adam_params.append(p)

    for name, p in model.head.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            head_fogo_params.append(p)
            head_pmt[id(p)] = 2
            if p.size(0) > 64:
                # [512, 512] intermediate FC → own codebook via layer_overrides
                head_plk[id(p)] = "head.fc"
            else:
                # [10, 512] classifier → tiny codebook via layer_overrides
                head_plk[id(p)] = "head.classifier"
        else:
            adam_params.append(p)

    return backbone_fogo_params, head_fogo_params, adam_params, backbone_pmt, backbone_plk, head_pmt, head_plk


def get_fogo_param_groups_tinyvit(model):
    backbone_fogo_params, head_fogo_params, adam_params = [], [], []
    backbone_pmt, backbone_plk = {}, {}
    head_pmt, head_plk = {}, {}
    attn_kws = ("to_q", "to_k", "to_v", "to_out")

    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            backbone_fogo_params.append(p)
            mt = 0 if (p.ndim == 2 and any(kw in name for kw in attn_kws)) else 1
            backbone_pmt[id(p)] = mt
            backbone_plk[id(p)] = f"backbone.{name}"
        else:
            adam_params.append(p)

    for name, p in model.head.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            head_fogo_params.append(p)
            head_pmt[id(p)] = 2
            head_plk[id(p)] = f"head.{name}"
        else:
            adam_params.append(p)

    return backbone_fogo_params, head_fogo_params, adam_params, backbone_pmt, backbone_plk, head_pmt, head_plk


def get_fogo_param_groups_vgg16(model):
    backbone_fogo_params, head_fogo_params, adam_params = [], [], []
    backbone_pmt, backbone_plk = {}, {}
    head_pmt, head_plk = {}, {}

    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            backbone_fogo_params.append(p)
            backbone_pmt[id(p)] = 0
            backbone_plk[id(p)] = f"backbone.{name}"
        else:
            adam_params.append(p)

    for name, p in model.head.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            head_fogo_params.append(p)
            head_pmt[id(p)] = 2
            head_plk[id(p)] = f"head.{name}"
        else:
            adam_params.append(p)

    return backbone_fogo_params, head_fogo_params, adam_params, backbone_pmt, backbone_plk, head_pmt, head_plk


# =============================================================================
# FOGO optimizer (unchanged from user's code, kept accumulate_old_grad method)
# =============================================================================

class FOGO(torch.optim.Optimizer):
    def __init__(
        self, params,
        param_module_types=None, param_layer_keys=None,
        lr=0.02, weight_decay=0.01,
        momentum=0.95, momentum_fast=0.15,
        ns_steps_slow=5, ns_steps_fast=5,
        codebook_size=128, proj_dim=256,
        stage_shared_proj_dim=64,
        projection_seed=42, projection_dtype=torch.float16,
        beta_ema=0.97,
        epsilon_st=0.15, gamma_hi=0.01,
        gamma_st_min=0.15, gamma_st_max=0.60,
        lambda_hi=0.10, beta_r=0.95, kappa=0.20,
        tau_plus=1.0, tau_minus=1.0,
        epsilon_lt=0.05, gamma_lt=0.80, K_frz=32,
        gamma_lt_pos=0.15,
        stage_freeze_quotas=None,
        freeze_quota_multiplier=1.0,
        lambda_c=0.075, top_r=4,
        lambda_prox=1.0, xi=0.3,
        reset_threshold=0.1, reset_every=200,
        eps=1e-6, update_scale=0.05, log_every=100,
        use_orthogonalization=True,
        task_id=0, codebook_state_dict=None,
        replay_enable=False, replay_batch_size=8,
        replay_strength=0.05, replay_rho=5.0,
        replay_trigger_only=False, replay_min_cos=0.00,
        max_active_frozen=32, safe_gamma=True, lt_target_radius=1.0,
        cb_compress_strategy="importance",
        cb_usage_weight=1.0, cb_uniqueness_weight=1.0, cb_drift_weight=1.0,
        cb_old_weight=2.0, layer_overrides=None,
        # ── Second-order long-term memory (off by default: first-order FOGO
        #    is bit-for-bit unchanged when lt_grad_cov=False and
        #    identity_proj=False) ──────────────────────────────────────────
        lt_grad_cov=False,         # covariance memory of the filtered rows
        lt_act_decay=0.9,          # rho in Psi_t = rho*Psi_{t-1} + sum z z^T
        lt_act_th_base=0.97,       # energy threshold th = base + inc*task
        lt_act_th_inc=0.003,
        lt_quota_ratio=0.1,        # per-task cap: floor(ratio * d) columns
        frozen_budget_ratio=0.5,   # lifetime cap: floor(ratio * d) columns
        identity_proj=False,       # use Pi = I whenever d >= row_dim
        **unused_kwargs,
    ):
        params = list(params)
        if not params:
            raise ValueError("FOGO: empty params.")

        self._device = params[0].device
        self._param_module_types = param_module_types or {}
        self._param_layer_keys = param_layer_keys or {}
        self._layer_overrides = layer_overrides or {}
        self.projection_seed = int(projection_seed)
        self.projection_dtype = projection_dtype
        self.stage_shared_proj_dim = int(stage_shared_proj_dim)

        self.lt_grad_cov = bool(lt_grad_cov)
        self.lt_act_decay = float(lt_act_decay)
        self.lt_act_th_base = float(lt_act_th_base)
        self.lt_act_th_inc = float(lt_act_th_inc)
        self.lt_quota_ratio = float(lt_quota_ratio)
        self.frozen_budget_ratio = float(frozen_budget_ratio)
        self.identity_proj = bool(identity_proj)

        self._codebooks: Dict[Tuple, CodebookState] = {}
        self._projections: Dict[Tuple, ProjectionState] = {}

        self._task_counter = int(task_id)
        self._step_count = 0
        self._step_times: List[float] = []

        self.stage_freeze_quotas = stage_freeze_quotas or {
            "backbone.stem":   4,
            "backbone.layer1": 8,
            "backbone.layer2": 12,
            "backbone.layer3": 16,
            "backbone.layer4": 24,
            "head.classifier": 8,
        }
        self.freeze_quota_multiplier = float(freeze_quota_multiplier)

        defaults = dict(
            lr=lr, weight_decay=weight_decay,
            momentum=momentum, momentum_fast=momentum_fast,
            ns_steps_slow=ns_steps_slow, ns_steps_fast=ns_steps_fast,
            codebook_size=codebook_size, proj_dim=proj_dim,
            stage_shared_proj_dim=stage_shared_proj_dim,
            beta_ema=beta_ema,
            epsilon_st=epsilon_st, gamma_hi=gamma_hi,
            gamma_st_min=gamma_st_min, gamma_st_max=gamma_st_max,
            lambda_hi=lambda_hi, beta_r=beta_r, kappa=kappa,
            tau_plus=tau_plus, tau_minus=tau_minus,
            epsilon_lt=epsilon_lt, gamma_lt=gamma_lt, K_frz=K_frz,
            gamma_lt_pos=gamma_lt_pos,
            lambda_c=lambda_c, top_r=top_r,
            lambda_prox=lambda_prox, xi=xi,
            reset_threshold=reset_threshold, reset_every=reset_every,
            eps=eps, update_scale=update_scale, log_every=log_every,
            use_orthogonalization=use_orthogonalization,
            replay_enable=replay_enable, replay_batch_size=replay_batch_size,
            replay_strength=replay_strength, replay_rho=replay_rho,
            replay_trigger_only=replay_trigger_only, replay_min_cos=replay_min_cos,
            max_active_frozen=max_active_frozen, safe_gamma=safe_gamma,
            lt_target_radius=lt_target_radius,
            cb_compress_strategy=cb_compress_strategy,
            cb_usage_weight=cb_usage_weight, cb_uniqueness_weight=cb_uniqueness_weight,
            cb_drift_weight=cb_drift_weight,
            freeze_quota_multiplier=freeze_quota_multiplier,
            cb_old_weight=cb_old_weight,
        )
        super().__init__(params, defaults)

        if unused_kwargs:
            print(f"[FOGO] Ignored unused kwargs: {sorted(unused_kwargs.keys())}")
        if codebook_state_dict is not None:
            self.load_codebook_state_dict(codebook_state_dict)

    def _param_shape(self, p: Tensor) -> Tuple[int, int]:
        if p.ndim == 2: return p.size(0), p.size(1)
        if p.ndim == 4: return p.size(0), p.size(1) * p.size(2) * p.size(3)
        raise ValueError(f"FOGO only supports ndim 2 or 4, got {p.ndim}.")

    def _get_stage_freeze_quota(self, stage_key: str, default_k: int) -> int:
        if stage_key in self.stage_freeze_quotas:
            return int(self.stage_freeze_quotas[stage_key])
        for prefix, k in self.stage_freeze_quotas.items():
            if stage_key.startswith(prefix):
                return int(k)
        return int(default_k)

    def _get_or_create_codebook(self, row_dim, col_dim, group, mt=0, layer_key=""):
        if layer_key == "": layer_key = f"unknown_mt{mt}"

        # Per-layer override: different C and d for different layer_keys
        ovr = self._layer_overrides.get(layer_key, {})
        C = int(ovr.get("codebook_size", group["codebook_size"]))
        ovr_proj = int(ovr.get("proj_dim", group["proj_dim"]))
        ovr_shared = int(ovr.get("stage_shared_proj_dim",
                         group.get("stage_shared_proj_dim", self.stage_shared_proj_dim)))
        d = min(int(row_dim), ovr_shared, ovr_proj)
        if d <= 0: d = min(int(row_dim), ovr_proj)

        cb_key = (layer_key, d, C)
        if cb_key not in self._codebooks:
            c = torch.empty(C, d, device=self._device, dtype=torch.float32)
            torch.nn.init.normal_(c)
            c = c / (c.norm(dim=-1, keepdim=True) + 1e-8)
            self._codebooks[cb_key] = CodebookState(c=c, S=c.clone(),
                N=torch.ones(C, device=self._device, dtype=torch.float32))
        cb = self._codebooks[cb_key]

        lam = float(group["lambda_prox"])
        proj_key = (layer_key, int(row_dim), int(d), float(lam), int(mt))
        if proj_key not in self._projections:
            if self.identity_proj and int(d) >= int(row_dim):
                # d == row_dim: the projected space IS the row space. No
                # Rademacher matrix, no proximal solve matrix; the lift in
                # _unproject reduces to a scalar blend.
                self._projections[proj_key] = ProjectionState(
                    Pi=None, inv_I_2lM=None,
                    row_dim=int(row_dim), d=int(row_dim), lam=lam)
            else:
                layer_hash = _stable_layer_hash(f"{layer_key}|row={row_dim}|d={d}|mt={mt}")
                seed = (self.projection_seed + 1000003 * int(row_dim) + 1009 * int(d)
                        + 17 * C + 999983 * int(mt) + layer_hash)
                Pi = make_rademacher_projection(int(row_dim), int(d), int(seed),
                                                self._device, self.projection_dtype)
                Pi_f = Pi.to(torch.float32)
                M = Pi_f.T @ Pi_f
                I = torch.eye(d, device=self._device, dtype=torch.float32)
                inv_I_2lM = torch.linalg.inv(I + 2.0 * lam * M)
                self._projections[proj_key] = ProjectionState(
                    Pi=Pi, inv_I_2lM=inv_I_2lM, row_dim=int(row_dim), d=int(d), lam=lam)
        return cb_key, cb, self._projections[proj_key]

    def set_task(self, task_id):
        self._task_counter = int(task_id)
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p].pop("B", None)
                self.state[p].pop("B_fast", None)
        # The covariance is accumulated within a task only; the basis lt_Q
        # built from it at the boundary persists.
        for cb in self._codebooks.values():
            cb.act_cov = None
            cb.act_n = 0.0
        total_frozen = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank)
                          for cb in self._codebooks.values())
        print(f"[FOGO] set_task({task_id})  stage_codebooks={len(self._codebooks)}  "
              f"shape_projections={len(self._projections)}  frozen_total={total_frozen}")

    def begin_task_snapshot(self):
        for cb in self._codebooks.values():
            cb.c_start = cb.c.clone().detach()

    def freeze_task_centroids(self, K_frz=None):
        K_frz_default = int(self.param_groups[0].get("K_frz", 32))
        K_frz = K_frz if K_frz is not None else K_frz_default
        group0 = self.param_groups[0]
        strategy = group0.get("cb_compress_strategy", "importance")
        multiplier = self.freeze_quota_multiplier

        frozen_by_stage = {}
        for key, cb in self._codebooks.items():
            stage_key, d, C_key = key
            C = cb.c.size(0)

            # ── Second-order branch: basis from the update covariance ──
            # Per-task cap floor(lt_quota_ratio * d) and lifetime cap
            # floor(frozen_budget_ratio * d), both in the row space (d == n
            # under identity_proj). The energy threshold decides how many of
            # the capped columns are actually added.
            if self.lt_grad_cov and cb.act_cov is not None:
                already = 0 if cb.lt_Q is None else cb.lt_Q.size(1)
                budget = int(self.frozen_budget_ratio * d)
                k_task = max(1, int(self.lt_quota_ratio * d))
                k_cap = min(k_task, max(0, budget - already))
                r_new, frac, th = self._freeze_grad_cov_basis(cb, k_cap)
                bank = 0 if cb.lt_Q is None else cb.lt_Q.size(1)
                print(f"[LT2] {stage_key:<18s} d={d:5d}  +{r_new:4d} dirs  "
                      f"bank={bank:5d}/{d}  energy={frac:.4f}  th={th:.4f}")
                frozen_by_stage[f"{stage_key}@{d}"] = r_new
                continue

            k_stage = int(self._get_stage_freeze_quota(stage_key, K_frz) * multiplier)
            k = min(k_stage, C)
            if k <= 0:
                frozen_by_stage[stage_key] = 0; continue

            scores = _centroid_freeze_scores(
                cb.c, cb.N, c_start=cb.c_start, strategy=strategy,
                usage_weight=float(group0.get("cb_usage_weight", 1.0)),
                uniqueness_weight=float(group0.get("cb_uniqueness_weight", 1.0)),
                drift_weight=float(group0.get("cb_drift_weight", 1.0)),
                old_score=cb.old_score,
                old_weight=float(group0.get("cb_old_weight", 2.0)),
            )
            topk_idx = _select_diverse_topk(cb.c, scores, k=k)
            importance = scores[topk_idx]
            if importance.sum() <= 1e-8 or not torch.isfinite(importance).all():
                importance = torch.ones_like(importance) / max(importance.numel(), 1)
            else:
                importance = importance / (importance.sum() + 1e-8)

            frozen_centroids = cb.c[topk_idx].clone().detach()
            frozen_centroids = frozen_centroids / (frozen_centroids.norm(dim=-1, keepdim=True) + 1e-8)

            # Store per-centroid replay alignment for adaptive LT protection
            if cb.old_score is not None and cb.old_score.numel() == C:
                replay_align = cb.old_score[topk_idx].clone().detach()
            else:
                replay_align = None

            cb.frozen_bank.append(FrozenCentroidSet(
                task_id=self._task_counter, centroids=frozen_centroids,
                importance=importance.clone().detach(),
                replay_alignment=replay_align))
            cb.lt_scale = _lt_spectral_scale(
                cb.frozen_bank,
                target_radius=float(group0.get("lt_target_radius", 1.0)))
            frozen_by_stage[stage_key] = k

        total_frozen = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank)
                          for cb in self._codebooks.values())
        print(f"[FOGO] task {self._task_counter} complete. "
              f"by_stage={frozen_by_stage}  total_frozen={total_frozen}")

    @torch.no_grad()
    def _freeze_grad_cov_basis(self, cb, k_cap):
        """Grow lt_Q from the task covariance Psi (= cb.act_cov), GPM-style.

            total     = tr(Psi)
            captured  = tr(Q^T Psi Q)            (existing basis Q)
            residual  = (I - QQ^T) Psi (I - QQ^T)
        Add residual eigenvectors in descending eigenvalue order until
        (captured + sum of new eigenvalues) / total >= th, with
        th = lt_act_th_base + lt_act_th_inc * task, capped at k_cap columns.
        Returns (n_added, captured energy fraction, th)."""
        S = 0.5 * (cb.act_cov + cb.act_cov.T)
        d = S.size(0)
        th = min(0.9999, self.lt_act_th_base + self.lt_act_th_inc * float(self._task_counter))
        if int(k_cap) <= 0:
            cb.act_cov = None; cb.act_n = 0.0
            return 0, 0.0, th
        total = torch.diagonal(S).sum().clamp_min(1e-12)

        Q_prev = cb.lt_Q
        if Q_prev is not None and Q_prev.numel() > 0:
            captured = ((S @ Q_prev) * Q_prev).sum()
            R = S - Q_prev @ (Q_prev.T @ S)
            S_res = R - (R @ Q_prev) @ Q_prev.T
            S_res = 0.5 * (S_res + S_res.T)
            r_prev = Q_prev.size(1)
        else:
            captured = torch.zeros((), device=S.device)
            S_res = S
            r_prev = 0

        free = max(0, d - r_prev)
        k_cap = max(0, min(int(k_cap), free))
        if k_cap == 0 or (captured / total).item() >= th:
            cb.act_cov = None; cb.act_n = 0.0
            return 0, (captured / total).item(), th

        evals, evecs = torch.linalg.eigh(S_res)
        evals = evals.flip(0).clamp_min(0.0)
        evecs = evecs.flip(1)
        cum = captured + torch.cumsum(evals, dim=0)
        need = int((cum / total < th).sum().item()) + 1
        r_new = max(1, min(need, k_cap))

        V = evecs[:, :r_new].contiguous()
        lam = evals[:r_new]
        if Q_prev is not None and Q_prev.numel() > 0:
            V = V - Q_prev @ (Q_prev.T @ V)          # re-orthogonalise against Q
            keep = V.norm(dim=0) > 1e-6
            V = V[:, keep]; lam = lam[keep]
            if V.size(1) == 0:
                cb.act_cov = None; cb.act_n = 0.0
                return 0, (captured / total).item(), th
            V = V / (V.norm(dim=0, keepdim=True) + 1e-12)
        r_new = V.size(1)

        cb.lt_Q = (torch.cat([Q_prev, V], dim=1)
                   if (Q_prev is not None and Q_prev.numel() > 0) else V).detach()

        # Mirror the new columns in frozen_bank for bookkeeping only (logs,
        # summaries); protection reads lt_Q, never this bank.
        imp = lam.clamp_min(0.0); imp = imp / (imp.sum() + 1e-12)
        cb.frozen_bank.append(FrozenCentroidSet(
            task_id=self._task_counter,
            centroids=V.T.contiguous().to(cb.c.dtype).clone().detach(),
            importance=imp.to(cb.c.dtype).clone().detach(),
            replay_alignment=None))
        cb.lt_scale = 1.0
        cb.act_cov = None; cb.act_n = 0.0
        frac = ((captured + lam.sum()) / total).item()
        return r_new, frac, th

    def memory_bytes(self, long_term_only: bool = True) -> int:
        """Persistent method memory in bytes.
        long_term_only=True: the across-task store only (lt_Q on the
        second-order branch, the frozen centroid bank otherwise; never both,
        since frozen_bank only mirrors lt_Q on the second-order branch).
        long_term_only=False adds the online codebook c.
        Excluded: the transient covariance accumulator, momentum buffers and
        the random projections (regenerable from projection_seed)."""
        lt = 0; st = 0
        for cb in self._codebooks.values():
            if cb.lt_Q is not None and cb.lt_Q.numel() > 0:
                lt += cb.lt_Q.numel() * cb.lt_Q.element_size()
            else:
                for fs in cb.frozen_bank:
                    lt += fs.centroids.numel() * fs.centroids.element_size()
                    lt += fs.importance.numel() * fs.importance.element_size()
            st += cb.c.numel() * cb.c.element_size()
        return int(lt if long_term_only else lt + st)

    def freeze_current_codebooks(self):
        self.freeze_task_centroids()

    @torch.no_grad()
    def accumulate_old_grad_scores(self, use_ns=True, ema=0.90):
        """
        Call AFTER backward(replay_loss) and BEFORE zero_grad().
        Reads p.grad to compute per-centroid alignment with replay gradient.
        Writes cb.old_score — used by _long_term_protect to modulate
        aligned suppression (centroids covered by replay get less suppress).
        """
        for group in self.param_groups:
            eps = float(group["eps"])
            for p in group["params"]:
                if p.grad is None or p.ndim not in (2, 4):
                    continue
                mt = self._param_module_types.get(id(p), 0)
                layer_key = self._param_layer_keys.get(id(p), f"param_{id(p)}")
                G = p.grad.view(p.grad.size(0), -1).float() if p.grad.ndim == 4 else p.grad.float()
                m, n = G.shape
                cb_key, cb, proj = self._get_or_create_codebook(n, m, group, mt, layer_key=layer_key)

                if use_ns:
                    O = zeropower_via_newtonschulz5(G, steps=int(group["ns_steps_fast"])).float()
                else:
                    O = G
                q_old = proj.fwd(O)
                q_old = q_old / (q_old.norm(dim=-1, keepdim=True) + eps)
                c_norm = cb.c / (cb.c.norm(dim=-1, keepdim=True) + eps)
                score = (c_norm @ q_old.T).abs().mean(dim=1)   # [C]

                if cb.old_score is None or cb.old_score.shape != score.shape:
                    cb.old_score = score.detach().clone()
                else:
                    cb.old_score.mul_(ema).add_(score.detach(), alpha=1.0 - ema)

    def _compute_update(self, p, group, mt, layer_key="", collect_metrics=False):
        g = p.grad
        if g is None: raise RuntimeError("Found param with None grad.")
        eps = float(group["eps"])
        G = g.view(g.size(0), -1).float() if g.ndim == 4 else g.float()
        orig_shape = g.shape
        st = self.state[p]

        use_orth = bool(group.get("use_orthogonalization", True))

        if "B" not in st: st["B"] = torch.zeros_like(G)
        B = st["B"]; B.mul_(float(group["momentum"])).add_(G)
        O_s = (zeropower_via_newtonschulz5(B, steps=int(group["ns_steps_slow"])).float()
               if use_orth else B.clone().float())

        if "B_fast" not in st: st["B_fast"] = torch.zeros_like(G)
        B_fast = st["B_fast"]; B_fast.mul_(float(group["momentum_fast"])).add_(G)
        O_f = (zeropower_via_newtonschulz5(B_fast, steps=int(group["ns_steps_fast"])).float()
               if use_orth else B_fast.clone().float())

        m, n = O_s.shape
        cb_key, cb, proj = self._get_or_create_codebook(n, m, group, mt, layer_key=layer_key)
        d = proj.d; C_size = cb.c.size(0)

        o_s = proj.fwd(O_s); o_f = proj.fwd(O_f)
        z = _slerp_blend(o_s, o_f, xi=float(group["xi"]), eps=eps)
        q = z / (z.norm(dim=-1, keepdim=True) + eps)

        z_tilde, r_bar_new, gamma_st_t, band_metrics = _angular_band_filter(
            z, q, cb.c,
            float(group["epsilon_st"]), float(group["gamma_hi"]),
            float(group["gamma_st_min"]), float(group["gamma_st_max"]),
            float(group["lambda_hi"]), float(group["beta_r"]), float(group["kappa"]),
            cb.r_bar, float(group["tau_plus"]), float(group["tau_minus"]),
            eps, collect_metrics)
        cb.r_bar = r_bar_new

        # ── Long-term protection ─────────────────────────────────────────
        # Second-order branch (backbone tensors only, mt != 2): accumulate the
        # covariance of the filtered rows and project out span(Q).
        # Otherwise: the first-order frozen-centroid operator, unchanged.
        second_order = self.lt_grad_cov and mt != 2
        if second_order:
            zf0 = z_tilde.float()
            cov = zf0.T @ zf0
            if cb.act_cov is None or cb.act_cov.shape != cov.shape:
                cb.act_cov = torch.zeros_like(cov); cb.act_n = 0.0
            cb.act_cov.mul_(self.lt_act_decay).add_(cov)
            cb.act_n = cb.act_n * self.lt_act_decay + float(zf0.size(0))

        Q_lt = (cb.lt_Q if (second_order and cb.lt_Q is not None and cb.lt_Q.numel() > 0)
                else None)
        if second_order:
            lt_metrics = None
            if Q_lt is not None:
                zf = z_tilde.float()
                z_bar = (zf - (zf @ Q_lt) @ Q_lt.T).to(z_tilde.dtype)
                if collect_metrics:
                    lt_metrics = {
                        "lt/n_frozen_total": float(Q_lt.size(1)),
                        "lt/n_frozen_active": float(Q_lt.size(1)),
                        "lt/deflation_ratio": (z_bar.norm(dim=-1)
                                               / (z_tilde.norm(dim=-1) + eps)).mean().item(),
                    }
            else:
                z_bar = z_tilde
        else:
            z_bar, lt_metrics = _long_term_protect(
                z_tilde, cb.frozen_bank,
                float(group["epsilon_lt"]), float(group["gamma_lt"]), eps,
                collect_metrics,
                bool(group["replay_enable"]), int(group["replay_batch_size"]),
                float(group["replay_strength"]), float(group["replay_rho"]),
                bool(group["replay_trigger_only"]), float(group["replay_min_cos"]),
                gamma_lt_pos=float(group.get("gamma_lt_pos", 0.15)),
                max_active_frozen=int(group.get("max_active_frozen", 32)),
                safe_gamma=bool(group.get("safe_gamma", True)),
                importance_scale=cb.lt_scale)

        hat_O = _unproject(O_s, o_s, z_bar, proj)

        # The lift adds O_s back (a 1/(1+2*lam) leak inside span(Q)), so the
        # projection is applied once more to the update that reaches the
        # weights. Exact only under identity Pi (row space == z space).
        if Q_lt is not None and proj.is_identity:
            hat_O = hat_O - (hat_O @ Q_lt) @ Q_lt.T

        metrics = None
        if collect_metrics:
            metrics = {}
            if band_metrics: metrics.update(band_metrics)
            if lt_metrics: metrics.update(lt_metrics)
            O_s_norm = O_s.norm(); hat_O_norm = hat_O.norm()
            metrics.update({
                "dynamics/correction_ratio": ((hat_O - O_s).norm() / (O_s_norm + eps)).item(),
                "dynamics/hat_O_vs_O_s_ratio": (hat_O_norm / (O_s_norm + eps)).item(),
                "dynamics/O_s_norm": O_s_norm.item(),
                "streams/o_s_norm_mean": o_s.norm(dim=-1).mean().item(),
                "streams/z_norm_mean": z.norm(dim=-1).mean().item(),
                "streams/z_bar_norm_mean": z_bar.norm(dim=-1).mean().item(),
                "_meta/tag": layer_key.replace(".", "_") + f"_d{d}_C{C_size}",
            })
        return (hat_O.view(orig_shape) if g.ndim == 4 else hat_O), cb_key, q, metrics

    def _flush_codebook_updates(self, cb_accum, collect_metrics=False):
        scalars, hists = {}, {}
        for key, acc in cb_accum.items():
            cb = self._codebooks[key]
            stage_key, d, C = key
            tag = f"{stage_key.replace('.', '_')}_d{d}_C{C}"
            eps = acc["eps"]

            eff_beta = min(acc["beta_ema"], 1.0 - 1.0 / (self._step_count + 1))
            cb.S.mul_(eff_beta).add_(acc["s_j"], alpha=(1.0 - eff_beta))
            cb.N.mul_(eff_beta).add_(acc["m_j"], alpha=(1.0 - eff_beta))

            tilde_c = cb.S / (cb.N[:, None] + eps)
            c_new, decor_shift = _apply_decorrelation(tilde_c, cb.c, acc["lambda_c"], acc["top_r"], eps)
            c_new = torch.nan_to_num(c_new, nan=0.0) / (c_new.norm(dim=-1, keepdim=True) + eps)
            cb.c.copy_(c_new)

            u_t = (acc["m_j"] > 0).float().mean().item()
            u_beta = min(0.99, 1.0 - 1.0 / (self._step_count + 1))
            cb.u_ema = u_beta * cb.u_ema + (1.0 - u_beta) * u_t

            n_dead = 0
            if self._step_count % acc["reset_every"] == 0:
                dead = cb.N < acc["reset_threshold"]
                n_dead = int(dead.sum().item())
                if n_dead > 0:
                    idx = dead.nonzero(as_tuple=True)[0]
                    z_pool = acc.get("z_units", [])
                    if z_pool:
                        pool = torch.cat(z_pool, dim=0)
                        perm = torch.randperm(pool.size(0), device=pool.device)
                        n_pick = min(n_dead, pool.size(0))
                        seeds = pool[perm[:n_pick]].to(cb.c.dtype)
                        cb.c[idx[:n_pick]] = seeds; cb.S[idx[:n_pick]] = seeds; cb.N[idx[:n_pick]] = 1.0
                        if n_pick < n_dead:
                            r = torch.randn(n_dead - n_pick, d, device=self._device, dtype=cb.c.dtype)
                            r = r / (r.norm(dim=-1, keepdim=True) + 1e-8)
                            cb.c[idx[n_pick:]] = r; cb.S[idx[n_pick:]] = r; cb.N[idx[n_pick:]] = 1.0
                    else:
                        r = torch.randn(n_dead, d, device=self._device, dtype=cb.c.dtype)
                        r = r / (r.norm(dim=-1, keepdim=True) + 1e-8)
                        cb.c[idx] = r; cb.S[idx] = r; cb.N[idx] = 1.0
            cb.total_resets += n_dead

            n_frozen_total = sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            scalars.update({
                f"codebook/utilization/{tag}": u_t, f"codebook/u_ema/{tag}": cb.u_ema,
                f"codebook/decor_shift/{tag}": decor_shift, f"codebook/N_j_mean/{tag}": cb.N.mean().item(),
                f"codebook/dead_reset/{tag}": float(n_dead), f"codebook/r_bar/{tag}": cb.r_bar,
                f"codebook/n_frozen_total/{tag}": float(n_frozen_total),
            })
            hists[f"N_j/{tag}"] = cb.N.detach().cpu().float().numpy()
        return scalars, hists

    @torch.no_grad()
    def step(self, closure=None):
        import numpy as np
        loss = None
        if closure is not None:
            with torch.enable_grad(): loss = closure()

        self._step_count += 1
        do_log = self._step_count % int(self.param_groups[0]["log_every"]) == 0
        t_start = time.monotonic()
        self._last_fogo_norms: Dict[int, float] = {}  # id(p) → ||effective FOGO update||

        all_param_metrics = []
        for group in self.param_groups:
            lr = float(group["lr"]); wd = float(group["weight_decay"])
            eps = float(group["eps"]); upd_scale = float(group["update_scale"])

            cb_accum = {}
            for p_pre in group["params"]:
                if p_pre.ndim not in (2, 4): continue
                mt_pre = self._param_module_types.get(id(p_pre), 0)
                m_pre, n_pre = self._param_shape(p_pre)
                lk_pre = self._param_layer_keys.get(id(p_pre), f"param_{id(p_pre)}")
                key_pre, _, _ = self._get_or_create_codebook(n_pre, m_pre, group, mt_pre, layer_key=lk_pre)
                if key_pre not in cb_accum:
                    _, d_sz, C_sz = key_pre
                    cb_accum[key_pre] = dict(
                        m_j=torch.zeros(C_sz, device=self._device, dtype=torch.float32),
                        s_j=torch.zeros(C_sz, d_sz, device=self._device, dtype=torch.float32),
                        z_units=[], beta_ema=float(group["beta_ema"]), eps=eps,
                        reset_threshold=float(group["reset_threshold"]),
                        reset_every=int(group["reset_every"]),
                        lambda_c=float(group["lambda_c"]), top_r=int(group["top_r"]))

            for p in group["params"]:
                if p.grad is None: continue
                if p.ndim not in (2, 4): continue
                mt = self._param_module_types.get(id(p), 0)
                layer_key = self._param_layer_keys.get(id(p), f"param_{id(p)}")
                hat_O, cb_key, q, m_dict = self._compute_update(p, group, mt, layer_key, do_log)

                acc = cb_accum[cb_key]
                _kmeans_assign_stats(q, self._codebooks[cb_key].c, acc["m_j"], acc["s_j"])
                acc["z_units"].append(q.detach())

                p.mul_(1.0 - lr * wd)
                upd = hat_O.to(p.dtype)
                m_p, _ = self._param_shape(p)
                n_p = p.numel() // m_p
                gamma_t = upd_scale * math.sqrt(float(m_p * n_p)) / upd.norm().clamp(min=1e-8)
                self._last_fogo_norms[id(p)] = (lr * gamma_t * upd.norm()).item()
                p.add_(upd, alpha=-lr * gamma_t)
                if m_dict is not None: all_param_metrics.append(m_dict)

            self._flush_codebook_updates(cb_accum, do_log)

        step_time = time.monotonic() - t_start
        self._step_times.append(step_time)
        if not do_log: return None

        log = {"fogo/step": float(self._step_count)}
        if all_param_metrics:
            scalar_keys = [k for k in all_param_metrics[0]
                          if not k.startswith("_hist/") and not k.startswith("_meta/")]
            for k in scalar_keys:
                vals = [m[k] for m in all_param_metrics if k in m]
                if vals: log[k] = float(np.mean(vals))
            stage_groups = defaultdict(list)
            for m_dict in all_param_metrics:
                stage_groups[m_dict.get("_meta/tag", "unknown")].append(m_dict)
            for tag, dicts in stage_groups.items():
                for k in scalar_keys:
                    vals = [m[k] for m in dicts if k in m]
                    if vals: log[f"{k}/{tag}"] = float(np.mean(vals))

        log["codebook/num_stage_codebooks"] = float(len(self._codebooks))
        log["codebook/num_shape_projections"] = float(len(self._projections))
        total_frozen = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank)
                          for cb in self._codebooks.values())
        log["longterm/K_total_frozen"] = float(total_frozen)
        log["efficiency/step_time_ms"] = step_time * 1000.0
        return log

    def codebook_state_dict(self):
        return {"codebooks": self._codebooks, "projections": self._projections,
                "task_counter": self._task_counter,
                "stage_freeze_quotas": self.stage_freeze_quotas,
                "stage_shared_proj_dim": self.stage_shared_proj_dim}

    def load_codebook_state_dict(self, state):
        if not isinstance(state, dict): self._codebooks = state; return
        if "codebooks" in state:
            self._codebooks = state.get("codebooks", {})
            self._projections = state.get("projections", {})
            self._task_counter = state.get("task_counter", self._task_counter)
            if "stage_freeze_quotas" in state: self.stage_freeze_quotas = state["stage_freeze_quotas"]
            if "stage_shared_proj_dim" in state: self.stage_shared_proj_dim = int(state["stage_shared_proj_dim"])
            return
        if "current" in state: self._codebooks = state.get("current", {}); return
        self._codebooks = state

    def print_codebook_map(self):
        total_frozen = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank)
                          for cb in self._codebooks.values())
        print(f"\n{'─'*78}")
        print(f"  FOGO  task={self._task_counter}  stage_cbs={len(self._codebooks)}  "
              f"projections={len(self._projections)}  frozen={total_frozen}")
        print(f"{'─'*78}")
        for key, cb in sorted(self._codebooks.items(), key=lambda x: str(x[0])):
            stage_key, d, C = key
            n_frozen = sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            quota = self._get_stage_freeze_quota(stage_key, int(self.param_groups[0].get("K_frz", 32)))
            print(f"  stage={stage_key:<24} d={d:<4} C={C:<4} quota={quota:<3} "
                  f"u_ema={cb.u_ema:.3f} resets={cb.total_resets} frozen={n_frozen}")
        print(f"{'─'*78}\n")

    def get_frozen_bank_summary(self):
        out = {}
        for key, cb in self._codebooks.items():
            stage_key, d, C = key
            tag = f"{stage_key.replace('.', '_')}_d{d}_C{C}"
            out[tag] = {"stage": stage_key, "d": d, "C": C,
                "n_tasks": len(cb.frozen_bank),
                "total_frozen": sum(fs.centroids.size(0) for fs in cb.frozen_bank)}
        return out


# =============================================================================
# Wrapper: FOGO backbone + FOGO head (classifier only) + AdamW aux
# =============================================================================

class FOGOWithSeparateHead:
    """
    Backbone FOGO: conv layers + head intermediate FC [512,512]
      → stage-shared codebooks (stem, layer1-4, head_fc)
    Head FOGO: classifier [10,512] only
      → tiny codebook (d=16, C=12), each centroid ≈ 1 class direction
    Aux: AdamW for 1D params
    """
    def __init__(
        self, backbone_fogo_params, head_fogo_params, adam_params,
        backbone_param_module_types=None, backbone_param_layer_keys=None,
        head_param_module_types=None, head_param_layer_keys=None,
        backbone_fogo_lr=0.02, head_fogo_lr=None, adam_lr=1e-3,
        weight_decay=0.01, adam_betas=(0.9, 0.95), adam_eps=1e-8,
        codebook_state_dict=None, task_id=0,
        **fogo_kwargs,
    ):
        if head_fogo_lr is None:
            head_fogo_lr = backbone_fogo_lr

        backbone_cb_state, head_cb_state = None, None
        if isinstance(codebook_state_dict, dict):
            if "backbone" in codebook_state_dict or "head" in codebook_state_dict:
                backbone_cb_state = codebook_state_dict.get("backbone")
                head_cb_state = codebook_state_dict.get("head")
            else:
                backbone_cb_state = codebook_state_dict

        backbone_kwargs = dict(fogo_kwargs)

        # ── Pop head_fc config (intermediate FC [512,512]) ────────────
        head_fc_codebook_size = int(backbone_kwargs.pop("head_fc_codebook_size", 48))
        head_fc_proj_dim = int(backbone_kwargs.pop("head_fc_proj_dim", 96))
        head_fc_stage_shared = int(backbone_kwargs.pop("head_fc_stage_shared_proj_dim", head_fc_proj_dim))
        head_fc_K_frz = int(backbone_kwargs.pop("head_fc_K_frz", 6))

        # ── Pop classifier config ([10,512] or similar) ──────────────
        clf_codebook_size = int(backbone_kwargs.pop("head_codebook_size", 12))
        clf_proj_dim = int(backbone_kwargs.pop("head_proj_dim", 16))
        clf_stage_shared = int(backbone_kwargs.pop("head_stage_shared_proj_dim", clf_proj_dim))
        clf_K_frz = int(backbone_kwargs.pop("head_K_frz", 3))

        head_gamma_lt = float(backbone_kwargs.pop(
            "head_gamma_lt", float(backbone_kwargs.get("gamma_lt", 1.0))))
        head_update_scale = float(backbone_kwargs.pop(
            "head_update_scale", float(backbone_kwargs.get("update_scale", 0.05))))
        backbone_kwargs.pop("head_lr", None)

        # Head FOGO defaults = head_fc settings (larger tensor)
        head_kwargs = dict(backbone_kwargs)
        head_kwargs["codebook_size"] = head_fc_codebook_size
        head_kwargs["proj_dim"] = head_fc_proj_dim
        head_kwargs["stage_shared_proj_dim"] = head_fc_stage_shared
        head_kwargs["K_frz"] = head_fc_K_frz
        head_kwargs["gamma_lt"] = head_gamma_lt
        head_kwargs["update_scale"] = head_update_scale
        head_kwargs["stage_freeze_quotas"] = {
            "head.fc": head_fc_K_frz,
            "head.classifier": clf_K_frz,
        }
        # The head keeps the first-order (frozen-centroid) long-term memory
        # in every configuration; second-order memory is a backbone option.
        head_kwargs["lt_grad_cov"] = False
        head_kwargs["identity_proj"] = False

        # Per-layer overrides: classifier gets tiny codebook
        head_layer_overrides = {
            "head.classifier": {
                "codebook_size": clf_codebook_size,
                "proj_dim": clf_proj_dim,
                "stage_shared_proj_dim": clf_stage_shared,
            },
        }

        self._fogo_backbone = FOGO(
            params=backbone_fogo_params,
            param_module_types=backbone_param_module_types,
            param_layer_keys=backbone_param_layer_keys,
            lr=backbone_fogo_lr, weight_decay=weight_decay,
            codebook_state_dict=backbone_cb_state, task_id=task_id,
            **backbone_kwargs,
        )

        self._fogo_head = None
        if len(list(head_fogo_params)) > 0:
            self._fogo_head = FOGO(
                params=head_fogo_params,
                param_module_types=head_param_module_types,
                param_layer_keys=head_param_layer_keys,
                lr=head_fogo_lr, weight_decay=weight_decay,
                codebook_state_dict=head_cb_state, task_id=task_id,
                layer_overrides=head_layer_overrides,
                **head_kwargs,
            )

        self._adam_aux = torch.optim.AdamW(
            adam_params, lr=adam_lr,
            betas=adam_betas, eps=adam_eps, weight_decay=weight_decay)

        self.param_groups = list(self._fogo_backbone.param_groups)
        if self._fogo_head is not None:
            self.param_groups += list(self._fogo_head.param_groups)
        self.param_groups += list(self._adam_aux.param_groups)

    def zero_grad(self, set_to_none=True):
        self._fogo_backbone.zero_grad(set_to_none=set_to_none)
        if self._fogo_head is not None:
            self._fogo_head.zero_grad(set_to_none=set_to_none)
        self._adam_aux.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None, replay_grads=None, replay_lr_scale=0.25):
        """
        Args:
            replay_grads: dict {id(p): grad_tensor} from replay backward.
                - FOGO params: scaled to FOGO update magnitude, applied after FOGO step
                - Adam params: injected BEFORE adam.step() → combined gradient
            replay_lr_scale: replay correction as fraction of FOGO update magnitude.
                0.25 = replay step is 25% the size of FOGO step per param.
        """
        # ── FOGO backbone + head: task-only gradient ──────────────────
        log_b = self._fogo_backbone.step(closure)
        log_h = self._fogo_head.step(None) if self._fogo_head is not None else None

        # ── Adam aux: inject replay → combined, then step ─────────────
        if replay_grads:
            with torch.no_grad():
                for pg in self._adam_aux.param_groups:
                    for p in pg['params']:
                        rg = replay_grads.get(id(p))
                        if rg is not None and p.grad is not None:
                            p.grad.add_(rg)
        self._adam_aux.step()

        # ── FOGO params: replay correction scaled to FOGO output norm ──
        # g'_replay = (||fogo_update|| / ||g_replay||) * g_replay * scale
        if replay_grads:
            eps = 1e-8
            with torch.no_grad():
                for fogo_opt in [self._fogo_backbone, self._fogo_head]:
                    if fogo_opt is None:
                        continue
                    for pg in fogo_opt.param_groups:
                        for p in pg['params']:
                            rg = replay_grads.get(id(p))
                            if rg is None:
                                continue
                            fogo_norm = fogo_opt._last_fogo_norms.get(id(p), 0.0)
                            rg_norm = rg.float().norm().item()
                            if rg_norm > eps and fogo_norm > eps:
                                scale = (fogo_norm / rg_norm) * replay_lr_scale
                                p.add_(rg, alpha=-scale)

        if log_b is None and log_h is None: return None
        log = {}
        if log_b: log.update({f"backbone/{k}": v for k, v in log_b.items()})
        if log_h: log.update({f"head/{k}": v for k, v in log_h.items()})
        return log

    def set_task(self, task_id):
        self._fogo_backbone.set_task(task_id)
        if self._fogo_head is not None: self._fogo_head.set_task(task_id)

    def begin_task_snapshot(self):
        self._fogo_backbone.begin_task_snapshot()
        if self._fogo_head is not None: self._fogo_head.begin_task_snapshot()

    def freeze_task_centroids(self, *a, **kw):
        self._fogo_backbone.freeze_task_centroids(*a, **kw)
        if self._fogo_head is not None: self._fogo_head.freeze_task_centroids(*a, **kw)

    def freeze_current_codebooks(self):
        self.freeze_task_centroids()

    def accumulate_old_grad_scores(self, use_ns=True, ema=0.90):
        self._fogo_backbone.accumulate_old_grad_scores(use_ns=use_ns, ema=ema)
        if self._fogo_head is not None:
            self._fogo_head.accumulate_old_grad_scores(use_ns=use_ns, ema=ema)

    def codebook_state_dict(self):
        return {
            "backbone": self._fogo_backbone.codebook_state_dict(),
            "head": self._fogo_head.codebook_state_dict() if self._fogo_head else None,
        }

    def load_codebook_state_dict(self, s):
        if isinstance(s, dict) and ("backbone" in s or "head" in s):
            if s.get("backbone"): self._fogo_backbone.load_codebook_state_dict(s["backbone"])
            if self._fogo_head and s.get("head"):
                self._fogo_head.load_codebook_state_dict(s["head"])
        else:
            self._fogo_backbone.load_codebook_state_dict(s)

    def memory_bytes(self, long_term_only: bool = True) -> int:
        total = self._fogo_backbone.memory_bytes(long_term_only)
        if self._fogo_head:
            total += self._fogo_head.memory_bytes(long_term_only)
        return int(total)

    def print_codebook_map(self):
        print("\n[FOGO] Backbone + head_fc codebooks")
        self._fogo_backbone.print_codebook_map()
        if self._fogo_head:
            print("[FOGO] Classifier codebook (tiny)")
            self._fogo_head.print_codebook_map()

    def get_frozen_bank_summary(self):
        return {
            "backbone": self._fogo_backbone.get_frozen_bank_summary(),
            "head": self._fogo_head.get_frozen_bank_summary() if self._fogo_head else {},
        }

    def state_dict(self):
        return {
            "fogo_backbone": self._fogo_backbone.state_dict(),
            "fogo_head": self._fogo_head.state_dict() if self._fogo_head else None,
            "adam_aux": self._adam_aux.state_dict(),
        }

    def load_state_dict(self, sd):
        if "fogo_backbone" in sd:
            self._fogo_backbone.load_state_dict(sd["fogo_backbone"])
            if self._fogo_head and sd.get("fogo_head"):
                self._fogo_head.load_state_dict(sd["fogo_head"])
            self._adam_aux.load_state_dict(sd.get("adam_aux", sd.get("adam", {})))
        elif "fogo" in sd:
            self._fogo_backbone.load_state_dict(sd["fogo"])
            if "adam" in sd: self._adam_aux.load_state_dict(sd["adam"])


# =============================================================================
# Factory
# =============================================================================

def get_fogo_optimizer(model, model_type, lr=1e-3, weight_decay=0.01,
                       codebook_state_dict=None, task_id=0,
                       gamma_lt=0.8, K_frz=32, **fogo_kwargs):
    _mt = model_type.upper()
    if _mt == 'RESNET18':
        backbone_p, head_p, adam_p, bb_pmt, bb_plk, hd_pmt, hd_plk = get_fogo_param_groups_resnet18(model)
    elif _mt in ('TINYVIT', 'VIT', 'TINVIT'):
        backbone_p, head_p, adam_p, bb_pmt, bb_plk, hd_pmt, hd_plk = get_fogo_param_groups_tinyvit(model)
    elif _mt == 'VGG16':
        backbone_p, head_p, adam_p, bb_pmt, bb_plk, hd_pmt, hd_plk = get_fogo_param_groups_vgg16(model)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'")

    n_bb, n_bb_p, _ = _count_param_stats(backbone_p)
    n_hd, n_hd_p, _ = _count_param_stats(head_p)
    n_ad, n_ad_p, _ = _count_param_stats(adam_p)
    n_total = n_bb_p + n_hd_p + n_ad_p

    fogo_kwargs.setdefault("gamma_lt", gamma_lt)
    fogo_kwargs.setdefault("K_frz", K_frz)
    fogo_kwargs.setdefault("stage_shared_proj_dim", 128)
    fogo_kwargs.setdefault("freeze_quota_multiplier", 1.0)
    fogo_kwargs.setdefault("stage_freeze_quotas", {
        "backbone.stem": 16, "backbone.layer1": 16, "backbone.layer2": 16,
        "backbone.layer3": 16, "backbone.layer4": 20,
    })

    head_fogo_lr = float(fogo_kwargs.pop("head_lr", lr / 2))
    aux_adam_lr = float(fogo_kwargs.pop("adam_lr", lr / 2))

    fc_C = int(fogo_kwargs.get("head_fc_codebook_size", 48))
    fc_d = int(fogo_kwargs.get("head_fc_proj_dim", 96))
    fc_K = int(fogo_kwargs.get("head_fc_K_frz", 6))
    clf_C = int(fogo_kwargs.get("head_codebook_size", 12))
    clf_d = int(fogo_kwargs.get("head_proj_dim", 16))
    clf_K = int(fogo_kwargs.get("head_K_frz", 3))

    stage_keys = sorted(set(bb_plk.values()))
    stage_quotas = fogo_kwargs.get("stage_freeze_quotas", {})
    bb_frozen_est = sum(int(stage_quotas.get(k, K_frz)) for k in stage_keys)

    print("\n" + chr(9472) * 72)
    print("[FOGO: backbone=FOGO | head_fc=FOGO | classifier=FOGO(tiny) | aux=Adam]")
    print(f"  FOGO-backbone  : {n_bb:4d} tensors | {n_bb_p:12,d} params | {100*n_bb_p/max(n_total,1):.2f}%  lr={lr:.1e}")
    print(f"  FOGO-head      : {n_hd:4d} tensors | {n_hd_p:12,d} params | {100*n_hd_p/max(n_total,1):.2f}%  lr={head_fogo_lr:.1e}")
    print(f"  Adam-aux       : {n_ad:4d} tensors | {n_ad_p:12,d} params | {100*n_ad_p/max(n_total,1):.2f}%  lr={aux_adam_lr:.1e}")
    print(f"  Total          : {n_bb+n_hd+n_ad:4d} tensors | {n_total:12,d} params")
    print(chr(9472) * 72)
    print("[Codebook Plan — 3 groups]")
    print(f"  Backbone stages      : {len(stage_keys)} -> {stage_keys}")
    print(f"  Backbone quotas      : {stage_quotas}")
    print(f"  Backbone frozen/task : {bb_frozen_est}")
    print(f"  Head FC [512,512]    : C={fc_C}  d={fc_d}  K_frz={fc_K}")
    print(f"  Classifier [10,512]  : C={clf_C}  d={clf_d}  K_frz={clf_K}")
    print(f"  Total frozen/task    : {bb_frozen_est + fc_K + clf_K}")
    if fogo_kwargs.get("lt_grad_cov"):
        print(f"  Backbone LT mode     : SECOND-ORDER covariance basis "
              f"(rho={fogo_kwargs.get('lt_act_decay', 0.9)}, "
              f"quota={fogo_kwargs.get('lt_quota_ratio', 0.1)}*d/task, "
              f"budget={fogo_kwargs.get('frozen_budget_ratio', 0.5)}*d, "
              f"identity Pi={fogo_kwargs.get('identity_proj', False)}), hard projection")
    else:
        print(f"  Backbone LT mode     : first-order frozen centroids")
    print(chr(9472) * 72 + "\n")

    return FOGOWithSeparateHead(
        backbone_fogo_params=backbone_p, head_fogo_params=head_p, adam_params=adam_p,
        backbone_param_module_types=bb_pmt, backbone_param_layer_keys=bb_plk,
        head_param_module_types=hd_pmt, head_param_layer_keys=hd_plk,
        backbone_fogo_lr=lr,
        head_fogo_lr=head_fogo_lr,
        adam_lr=aux_adam_lr,
        weight_decay=weight_decay,
        codebook_state_dict=codebook_state_dict, task_id=task_id,
        **fogo_kwargs,
    )