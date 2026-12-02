# ──────────────────────────────────────────────────────────────────────────────
# FOGO (Forgetting-aware Orthogonalization Optimizer) for GPT-2 pretraining.
#
#   * dual-stream (slow / fast) momentum, each orthogonalised by Newton-Schulz,
#     fused by an adaptive SLERP (xi)
#   * rows projected by a Rademacher matrix Pi into d dimensions, where an online
#     codebook of C centroids per parameter shape is kept (EMA rate beta_ema)
#   * short-term angular-band filter: safe set S, over-aligned set H (deflated by
#     gamma_hi) and conflicting set C (suppressed by an adaptive gamma_st,t driven
#     by an EMA of the conflict ratio)
#   * long-term protection against frozen centroids (inactive in single-task
#     pretraining: the frozen bank stays empty)
#   * proximal lift back to the parameter space and final scaling
#     gamma_t = sigma * sqrt(mn) / (||O_hat||_F + eps)
#   * tracking of set sizes, conflict ratios and periodic centroid snapshots
# ──────────────────────────────────────────────────────────────────────────────

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch import Tensor


DEFAULT_SHAPE_NAMES: Dict[str, str] = {
    "768x2304": "c_attn",
    "768x768":  "c_proj",
    "768x3072": "mlp_fc",
    "3072x768": "mlp_proj",
}


# ══════════════════════════════════════════════════════════════════════════════
#  Newton–Schulz5
# ══════════════════════════════════════════════════════════════════════════════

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


# ══════════════════════════════════════════════════════════════════════════════
#  Rademacher Random Projection
# ══════════════════════════════════════════════════════════════════════════════

def make_rademacher_projection(
    row_dim: int, proj_dim: int, seed: int,
    device, dtype: torch.dtype = torch.float16, world_size: int = 1,
) -> Tensor:
    Pi = torch.empty(row_dim, proj_dim, device=device, dtype=dtype)
    use_dist = world_size > 1 and dist.is_available() and dist.is_initialized()
    if not use_dist:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        Pi.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0).mul_(1.0 / math.sqrt(proj_dim))
        return Pi
    if dist.get_rank() == 0:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        Pi.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0).mul_(1.0 / math.sqrt(proj_dim))
    dist.broadcast(Pi, src=0)
    return Pi


# ══════════════════════════════════════════════════════════════════════════════
#  Frozen Centroid Entry (for long-term memory bank)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class FrozenCentroidSet:
    """Centroids frozen after completing a task."""
    task_id:    int
    centroids:  Tensor     # (K_frz, d) unit-norm
    importance: Tensor     # (K_frz,)   ν_τ,k weights


# ══════════════════════════════════════════════════════════════════════════════
#  Codebook State
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CodebookState:
    c:            Tensor                          # (C, d) unit-norm centroids
    S:            Tensor                          # (C, d) running sum
    N:            Tensor                          # (C,)   running count
    Pi:           Tensor                          # (D, d) projection matrix
    inv_I_2lM:    Tensor                            # (d, d) precomputed (I+2λM)⁻¹
    u_ema:        float            = 0.0
    total_resets: int              = 0
    # Long-term frozen memory bank per codebook
    frozen_bank:  List[FrozenCentroidSet] = field(default_factory=list)
    # EMA conflict ratio for adaptive γ_st
    r_bar:        float            = 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _slerp_blend(o_s: Tensor, o_f: Tensor, xi: float, eps: float) -> Tensor:
    """
    Adaptive SLERP (Eq. 5–10 in paper):
      conflict (cos=-1) → xi_eff=0    → pure slow
      orthog   (cos= 0) → xi_eff=xi   → baseline
      align    (cos=+1) → xi_eff=2xi  → boost fast
    Rescales by slow-stream magnitude.
    """
    bar_s  = o_s / (o_s.norm(dim=-1, keepdim=True) + eps)
    bar_f  = o_f / (o_f.norm(dim=-1, keepdim=True) + eps)
    cos_sf = (bar_f * bar_s).sum(dim=-1, keepdim=True).clamp(-1 + eps, 1 - eps)
    theta  = torch.acos(cos_sf)
    # Adaptive xi: xi_eff = xi * (1 + cos) ∈ [0, 2*xi]
    xi_eff = (xi * (1.0 + cos_sf)).clamp(0.0, 1.0)
    xi_t   = xi_eff * theta
    perp   = bar_f - cos_sf * bar_s
    perp_n = perp.norm(dim=-1, keepdim=True)
    u      = torch.where(perp_n > 1e-3, perp / (perp_n + eps), torch.zeros_like(perp))
    # Rescale by slow-stream magnitude (Eq. 10)
    return o_s.norm(dim=-1, keepdim=True) * (torch.cos(xi_t) * bar_s + torch.sin(xi_t) * u)


def _kmeans_assign_stats(
    o: Tensor, c: Tensor,
    m_j_out: Tensor, s_j_out: Tensor,
) -> Tensor:
    """In-place k-means assignment. c must be unit-normalized."""
    assign = (o @ c.T).argmax(dim=-1)
    m_j_out.scatter_add_(0, assign, torch.ones_like(assign, dtype=o.dtype))
    s_j_out.scatter_add_(0, assign.unsqueeze(1).expand_as(o), o)
    return assign


def _apply_decorrelation(
    tilde_c: Tensor, c_prev: Tensor,
    lambda_c: float, top_r: int, eps: float,
) -> Tuple[Tensor, float]:
    """
    [DECOR] Decorrelation bias (Eq. 17–19 in paper):
      R_j = TopR({k≠j}, |<tilde_c_j, c_k>|)
      r_j = Σ_{k∈R_j} <tilde_c_j, c_k> * c_k
      c_j = normalize(tilde_c_j - λ_c * r_j)
    """
    if lambda_c == 0.0 or top_r == 0:
        raw = tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps)
        return raw, 0.0

    C, d = tilde_c.shape
    tilde_n = tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps)
    sim = tilde_n @ c_prev.T
    sim.fill_diagonal_(0.0)

    r = min(top_r, C - 1)
    _, topr_idx = sim.abs().topk(r, dim=-1)
    sim_topr = sim.gather(1, topr_idx)
    c_topr   = c_prev[topr_idx.reshape(-1)].reshape(C, r, d)
    r_j      = (sim_topr.unsqueeze(-1) * c_topr).sum(dim=1)

    shifted = tilde_c - lambda_c * r_j
    c_new   = shifted / (shifted.norm(dim=-1, keepdim=True) + eps)
    decor_shift_mean = (lambda_c * r_j).norm(dim=-1).mean().item()
    return c_new, decor_shift_mean


# ══════════════════════════════════════════════════════════════════════════════
#  Short-Term Angular-Band Filtering (Paper §4.4)
# ══════════════════════════════════════════════════════════════════════════════

def _angular_band_filter(
    z: Tensor,              # (m, d) fused update
    q: Tensor,              # (m, d) unit-norm direction of z
    c: Tensor,              # (C, d) unit-norm codebook centroids
    epsilon_st: float,      # angular band width
    gamma_hi: float,        # deflation strength for over-aligned
    gamma_st_min: float,    # min adaptive suppression
    gamma_st_max: float,    # max adaptive suppression
    lambda_hi: float,       # weight of hi-aligned in conflict ratio
    beta_r: float,          # EMA decay for conflict ratio
    kappa: float,           # saturation constant
    r_bar_prev: float,      # previous EMA conflict ratio
    tau_plus: float,        # temperature for positive weights
    tau_minus: float,       # temperature for negative weights
    eps: float,
    collect_metrics: bool = False,
) -> Tuple[Tensor, float, float, Optional[dict]]:
    """
    Returns: z_tilde, r_bar_new, gamma_st_t, metrics
    """
    metrics = {} if collect_metrics else None
    m, d = z.shape
    C    = c.size(0)

    # Cosine similarity: q (unit) @ c (unit)
    cos = q @ c.T  # (m, C)

    # ── Define angular-band sets (Eq. 20–21) ──────────────────────────────────
    safe_mask = cos.abs() <= epsilon_st            # S_i^st: near-orthogonal (safe)
    hi_mask   = cos > epsilon_st                   # H_i^st: over-aligned
    conf_mask = cos < -epsilon_st                  # C_i^st: conflicting

    # ── Over-aligned projection z_hi (Eq. 22, 24) ────────────────────────────
    # w_ij^hi = softmax(τ+ * <q_i, c_j>) over H_i
    hi_logits  = cos.masked_fill(~hi_mask, -1e9)
    hi_weights = torch.softmax(hi_logits * tau_plus, dim=-1)  # (m, C)
    hi_weights = hi_weights * hi_mask.float()  # zero out non-H entries

    # z_hi = Σ_j w_ij^hi * <z_i, c_j> * c_j
    dot    = z @ c.T  # (m, C) — <z_i, c_j>
    z_hi   = (hi_weights * dot) @ c  # (m, d)

    # ── Conflicting projection z_conf (Eq. 23, 25) ───────────────────────────
    # w_ik^conf = softmax(τ- * (-<q_i, c_k>)) over C_i
    conf_logits  = (-cos).masked_fill(~conf_mask, -1e9)
    conf_weights = torch.softmax(conf_logits * tau_minus, dim=-1)  # (m, C)
    conf_weights = conf_weights * conf_mask.float()

    # z_conf = Σ_k w_ik^conf * <z_i, c_k> * c_k
    z_conf = (conf_weights * dot) @ c  # (m, d)

    # ── Conflict ratio & adaptive γ_st (Eq. 26–29) ──────────────────────────
    z_norm      = z.norm(dim=-1)          # (m,)
    z_hi_norm   = z_hi.norm(dim=-1)       # (m,)
    z_conf_norm = z_conf.norm(dim=-1)     # (m,)

    r_i = (z_conf_norm + lambda_hi * z_hi_norm) / (z_norm + eps)  # (m,)
    r_t = r_i.mean().item()
    r_bar_new = beta_r * r_bar_prev + (1.0 - beta_r) * r_t

    gamma_st_t = gamma_st_min + (gamma_st_max - gamma_st_min) * (r_bar_new / (r_bar_new + kappa))

    # ── Corrected direction (Eq. 30) ─────────────────────────────────────────
    z_tilde = z - gamma_hi * z_hi - gamma_st_t * z_conf

    # ── Metrics ──────────────────────────────────────────────────────────────
    if collect_metrics:
        n_hi_per_sample   = hi_mask.float().sum(dim=-1)    # (m,)
        n_conf_per_sample = conf_mask.float().sum(dim=-1)  # (m,)
        n_safe_per_sample = safe_mask.float().sum(dim=-1)  # (m,)

        metrics["band/n_hi_mean"]       = n_hi_per_sample.mean().item()
        metrics["band/n_conf_mean"]     = n_conf_per_sample.mean().item()
        metrics["band/n_safe_mean"]     = n_safe_per_sample.mean().item()
        metrics["band/n_hi_std"]        = n_hi_per_sample.std().item()
        metrics["band/n_conf_std"]      = n_conf_per_sample.std().item()
        metrics["band/n_safe_std"]      = n_safe_per_sample.std().item()
        metrics["band/frac_hi"]         = n_hi_per_sample.mean().item() / C
        metrics["band/frac_conf"]       = n_conf_per_sample.mean().item() / C
        metrics["band/frac_safe"]       = n_safe_per_sample.mean().item() / C

        metrics["band/z_hi_norm_mean"]   = z_hi_norm.mean().item()
        metrics["band/z_conf_norm_mean"] = z_conf_norm.mean().item()
        metrics["band/z_hi_ratio_mean"]  = (z_hi_norm / (z_norm + eps)).mean().item()
        metrics["band/z_conf_ratio_mean"] = (z_conf_norm / (z_norm + eps)).mean().item()

        metrics["band/r_i_mean"]   = r_t
        metrics["band/r_i_std"]    = r_i.std().item()
        metrics["band/r_bar"]      = r_bar_new
        metrics["band/gamma_st_t"] = gamma_st_t
        metrics["band/gamma_hi"]   = gamma_hi

        # Deflation effect
        z_tilde_norm = z_tilde.norm(dim=-1)
        metrics["band/z_tilde_norm_mean"]  = z_tilde_norm.mean().item()
        metrics["band/deflation_ratio"]    = (z_tilde_norm / (z_norm + eps)).mean().item()

        # Direction change
        cos_z_ztilde = (
            (z / (z_norm.unsqueeze(-1) + eps)) *
            (z_tilde / (z_tilde_norm.unsqueeze(-1) + eps))
        ).sum(dim=-1)
        metrics["band/cos_z_ztilde_mean"] = cos_z_ztilde.mean().item()
        metrics["band/cos_z_ztilde_min"]  = cos_z_ztilde.min().item()

        # Histograms
        metrics["_hist/n_hi_per_sample"]   = n_hi_per_sample.detach().cpu().float().numpy()
        metrics["_hist/n_conf_per_sample"] = n_conf_per_sample.detach().cpu().float().numpy()
        metrics["_hist/n_safe_per_sample"] = n_safe_per_sample.detach().cpu().float().numpy()
        metrics["_hist/r_i"]               = r_i.detach().cpu().float().numpy()
        metrics["_hist/cos_z_ztilde"]      = cos_z_ztilde.detach().cpu().float().numpy()

    return z_tilde, r_bar_new, gamma_st_t, metrics


# ══════════════════════════════════════════════════════════════════════════════
#  Long-Term Near-Orthogonal Protection (Paper §4.5)
# ══════════════════════════════════════════════════════════════════════════════

def _long_term_protect(
    z_tilde: Tensor,           # (m, d) short-term corrected
    frozen_bank: List[FrozenCentroidSet],
    epsilon_lt: float,         # long-term angular tolerance
    gamma_lt: float,           # protection strength
    eps: float,
    collect_metrics: bool = False,
) -> Tuple[Tensor, Optional[dict]]:
    """
    Eq. 31–34 in paper:
      q̃_i = z̃_i / ||z̃_i||
      B_i^lt = {(τ,k) : |<q̃_i, c̄_τ,k>| > ε_lt}
      P_i^lt = Σ ν * c̄ c̄ᵀ
      z̄_i = (I - γ_lt * P_i^lt) z̃_i
    """
    metrics = {} if collect_metrics else None

    if not frozen_bank or gamma_lt == 0.0:
        if collect_metrics:
            metrics["lt/n_frozen_total"]    = 0
            metrics["lt/n_active_mean"]     = 0.0
            metrics["lt/protection_norm"]   = 0.0
            metrics["lt/deflation_ratio"]   = 1.0
        return z_tilde, metrics

    # Stack all frozen centroids and importance weights
    all_centroids = torch.cat([fs.centroids for fs in frozen_bank], dim=0)  # (K_total, d)
    all_importance = torch.cat([fs.importance for fs in frozen_bank], dim=0)  # (K_total,)
    K_total = all_centroids.size(0)

    # q̃_i = z̃_i / ||z̃_i||
    z_tilde_norm = z_tilde.norm(dim=-1, keepdim=True)
    q_tilde = z_tilde / (z_tilde_norm + eps)  # (m, d)

    # Cosine with frozen centroids
    cos_lt = q_tilde @ all_centroids.T  # (m, K_total)

    # Active set: |cos| > ε_lt
    active_mask = cos_lt.abs() > epsilon_lt  # (m, K_total)

    # P_i^lt * z̃_i = Σ_{(τ,k)∈B_i} ν_τ,k * c̄_τ,k * <c̄_τ,k, z̃_i>
    # = Σ ν_τ,k * <z̃_i, c̄_τ,k> * c̄_τ,k   (same as dot product with z_tilde)
    dot_zt_c = z_tilde @ all_centroids.T  # (m, K_total) — <z̃_i, c̄_τ,k>

    # Masked weighted projection
    # w[i,k] = ν_k * active_mask[i,k]
    w = active_mask.float() * all_importance.unsqueeze(0)  # (m, K_total)

    # P_i^lt z̃_i = Σ_k w[i,k] * dot_zt_c[i,k] * c̄_k
    P_z = (w * dot_zt_c) @ all_centroids  # (m, d)

    # z̄_i = (I - γ_lt * P_i^lt) z̃_i = z̃_i - γ_lt * P_z
    z_bar = z_tilde - gamma_lt * P_z

    if collect_metrics:
        n_active_per_sample = active_mask.float().sum(dim=-1)  # (m,)
        P_z_norm = P_z.norm(dim=-1)
        z_bar_norm = z_bar.norm(dim=-1)

        metrics["lt/n_frozen_total"]     = K_total
        metrics["lt/n_frozen_tasks"]     = len(frozen_bank)
        metrics["lt/n_active_mean"]      = n_active_per_sample.mean().item()
        metrics["lt/n_active_max"]       = n_active_per_sample.max().item()
        metrics["lt/n_active_std"]       = n_active_per_sample.std().item()
        metrics["lt/frac_active"]        = n_active_per_sample.mean().item() / max(K_total, 1)
        metrics["lt/protection_norm"]    = P_z_norm.mean().item()
        metrics["lt/deflation_ratio"]    = (z_bar_norm / (z_tilde_norm.squeeze(-1) + eps)).mean().item()
        metrics["lt/gamma_lt"]           = gamma_lt
        metrics["lt/epsilon_lt"]         = epsilon_lt

        # Direction change from protection
        cos_before_after = (
            (z_tilde / (z_tilde_norm + eps)) *
            (z_bar / (z_bar_norm.unsqueeze(-1) + eps))
        ).sum(dim=-1)
        metrics["lt/cos_before_after_mean"] = cos_before_after.mean().item()
        metrics["lt/cos_before_after_min"]  = cos_before_after.min().item()

        metrics["_hist/n_active_lt"]       = n_active_per_sample.detach().cpu().float().numpy()
        metrics["_hist/cos_before_after"]  = cos_before_after.detach().cpu().float().numpy()

    return z_bar, metrics


# ══════════════════════════════════════════════════════════════════════════════
#  ProxLift (Paper §4.6)
# ══════════════════════════════════════════════════════════════════════════════

def _unproject(
    O_s: Tensor, o_s: Tensor, z_bar: Tensor,
    Pi: Tensor, inv_I_2lM: Tensor, lam: float,
) -> Tensor:
    """
    ProxLift (Eq. 35–38): lift protected correction back to parameter space.
      Δz = z̄ - o_s
      u_prox = (I + 2λM)⁻¹ (2λ Δz)
      Ô_i = O_s + Π u_prox
    Always uses proximal solution — no linear fallback.
    """
    delta = z_bar - o_s
    u = (2.0 * lam) * (delta @ inv_I_2lM)
    return O_s + u @ Pi.T


def _estimate_flops_per_param(m: int, n: int, d: int, C: int, K_s: int, K_f: int) -> dict:
    p = min(m, n); q = max(m, n)
    ns    = 2 * p * p * q + p * p * p
    total = (K_s + K_f) * ns + 2*m*n*d + 15*m*d + 5*m*d*C + m*d*n
    return {
        "flops/ns_slow":    K_s * ns,
        "flops/ns_fast":    K_f * ns,
        "flops/projection": 2 * m * n * d,
        "flops/slerp":      15 * m * d,
        "flops/kmeans":     m * d * C,
        "flops/band_filter": 4 * m * d * C,
        "flops/unproject":  m * d * n,
        "flops/total":      total,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  FOGO v11
# ══════════════════════════════════════════════════════════════════════════════

class FOGO(torch.optim.Optimizer):
    """
    FOGO v11 — Multiscale Angular-Band Orthogonalisation with One Memory.

    Paper-aligned pipeline per step:
      1. Dual streams: slow/fast momentum → Newton–Schulz → project
      2. Geodesic fusion (SLERP)
      3. Online codebook update (EMA + decorrelation)
      4. Short-term angular-band filtering
      5. Long-term near-orthogonal protection
      6. Protected proximal lifting → parameter update

    Call freeze_task_centroids() at each task boundary for continual learning.
    """

    def __init__(
        self,
        params,
        lr:                   float = 0.02,
        weight_decay:         float = 0.01,
        momentum:             float = 0.95,
        momentum_fast:        float = 0.15,
        ns_steps_slow:        int   = 5,
        ns_steps_fast:        int   = 5,
        codebook_size:        int   = 256,
        proj_dim:             int   = 512,
        projection_seed:      int   = 21,
        beta_ema:             float = 0.96,

        # ── Short-term angular-band params ────────────────────────────────────
        epsilon_st:           float = 0.20,   # angular band width\

        gamma_hi:             float = 0.001,   # deflation of over-aligned -> 0.0
        gamma_st_min:         float = 0.15,   # min conflict suppression -> 0.0
        gamma_st_max:         float = 0.30,   # max conflict suppression -> 0.0

        lambda_hi:            float = 0.2,   # weight of hi in conflict ratio
        beta_r:               float = 0.95,   # EMA decay for conflict ratio
        kappa:                float = 0.15,   # saturation constant
        tau_plus:             float = 1.0,    # temperature for positive weights
        tau_minus:            float = 1.0,    # temperature for negative weights

        # ── Long-term protection params ───────────────────────────────────────
        epsilon_lt:           float = 0.05,   # long-term angular tolerance
        gamma_lt:             float = 0.80,   # protection strength
        K_frz:                int   = 32,     # top-K centroids to freeze per task

        # ── Codebook decorrelation ────────────────────────────────────────────
        lambda_c:             float = 0.05,
        top_r:                int   = 8,

        # ── Proximal lifting ──────────────────────────────────────────────────
        lambda_prox:          float = 1.0,

        # ── SLERP & misc ─────────────────────────────────────────────────────
        xi:                   float = 0.25,
        reset_threshold:      float = 0.1,
        eps:                  float = 1e-6,
        sigma:                float = 0.2,    # final scaling: σ√(mn) / ‖Ô‖_F
        total_steps:          Optional[int] = None,

        # ── Infra ─────────────────────────────────────────────────────────────
        rank:                 Optional[int] = None,
        world_size:           Optional[int] = None,
        custom_projections:   Optional[Dict[Tuple[int, int, int], Tensor]] = None,
        projection_by_rowdim: Optional[Dict] = None,
        log_every:            int   = 500,
        efficiency_log_every: int   = 200,
        centroid_snapshot_every: int = 10_000,  # save centroids for T-SNE (10K, 20K, ...)
        centroid_snapshot_dir: Optional[str] = None,  # auto-save dir; None = in-memory only
        device:               Optional[torch.device] = None,
        projection_dtype:     torch.dtype = torch.float16,
        shape_names:          Optional[Dict[str, str]] = None,
        param_module_types:   Optional[Dict[int, int]] = None,
    ):
        if rank is None or world_size is None:
            raise ValueError("rank and world_size are required. Single GPU: rank=0, world_size=1.")
        if world_size > 1 and (not dist.is_available() or not dist.is_initialized()):
            raise RuntimeError("torch.distributed must be initialised when world_size > 1.")

        self.rank             = int(rank)
        self.world_size       = int(world_size)
        self.projection_seed  = int(projection_seed)
        self.projection_dtype = projection_dtype
        self._shape_names     = shape_names or DEFAULT_SHAPE_NAMES
        self._param_module_types: Dict[int, int] = param_module_types or {}

        params = [*params]
        if not params:
            raise ValueError("FOGO received an empty parameter list.")
        if device is None:
            device = params[0].device
        self._device = device

        self._custom_projections: Dict[Tuple[int, int, int], Tensor] = custom_projections or {}
        self._projection_by_rowdim: Dict[int, Tensor] = projection_by_rowdim or {}
        self._codebooks:            Dict[Tuple[int, int, int, int, int], CodebookState] = {}
        self._pending_cb_scalars:   Dict[str, dict] = {}
        self._pending_cb_hists:     Dict[str, dict] = {}

        # Centroid snapshots for T-SNE visualization
        self._centroid_snapshots: List[dict] = []
        self._centroid_snapshot_every = centroid_snapshot_every
        self._centroid_snapshot_dir = centroid_snapshot_dir
        if centroid_snapshot_dir is not None:
            import os
            os.makedirs(centroid_snapshot_dir, exist_ok=True)

        # Task counter for continual learning
        self._task_counter: int = 0

        defaults = dict(
            lr=lr, weight_decay=weight_decay,
            momentum=momentum, momentum_fast=momentum_fast,
            ns_steps_slow=ns_steps_slow, ns_steps_fast=ns_steps_fast,
            codebook_size=codebook_size, proj_dim=proj_dim,
            beta_ema=beta_ema,
            epsilon_st=epsilon_st, gamma_hi=gamma_hi,
            gamma_st_min=gamma_st_min, gamma_st_max=gamma_st_max,
            lambda_hi=lambda_hi, beta_r=beta_r, kappa=kappa,
            tau_plus=tau_plus, tau_minus=tau_minus,
            epsilon_lt=epsilon_lt, gamma_lt=gamma_lt, K_frz=K_frz,
            lambda_c=lambda_c, top_r=top_r,
            lambda_prox=lambda_prox,
            xi=xi, reset_threshold=reset_threshold,
            eps=eps, sigma=sigma,
            total_steps=total_steps,
            log_every=log_every, efficiency_log_every=efficiency_log_every,
        )

        self._step_count:     int         = 0
        self._step_times:     List[float] = []
        self._peak_mem_bytes: List[int]   = []

        param_groups = []
        for size in {p.numel() for p in params}:
            buf = torch.empty(self.world_size, size, dtype=torch.bfloat16, device=device)
            group = dict(
                params=[p for p in params if p.numel() == size],
                update_buffer=buf,
                update_buffer_views=[buf[i] for i in range(self.world_size)],
            )
            param_groups.append(group)

        super().__init__(param_groups, defaults)

        # ── Print full hyperparameter summary ─────────────────────────────────
        if self.world_size == 1 or self.rank == 0:
            n_params = sum(p.numel() for p in params)
            n_groups = len(param_groups)
            print(f"\n{'═'*70}")
            print(f"  FOGO v11 — Multiscale Angular-Band Orthogonalisation")
            print(f"{'═'*70}")
            print(f"  Params: {n_params:,} across {n_groups} group(s), "
                  f"rank={self.rank}, world_size={self.world_size}")
            print(f"{'─'*70}")
            print(f"  Core:")
            print(f"    lr={lr}, wd={weight_decay}, sigma={sigma}")
            print(f"    momentum_slow={momentum}, momentum_fast={momentum_fast}")
            print(f"    ns_steps: slow={ns_steps_slow}, fast={ns_steps_fast}")
            print(f"    codebook_size={codebook_size}, proj_dim={proj_dim}")
            print(f"    beta_ema={beta_ema}, xi={xi}")
            print(f"{'─'*70}")
            print(f"  Short-term angular-band:")
            print(f"    epsilon_st={epsilon_st}, gamma_hi={gamma_hi}")
            print(f"    gamma_st: [{gamma_st_min}, {gamma_st_max}]")
            print(f"    lambda_hi={lambda_hi}, beta_r={beta_r}, kappa={kappa}")
            print(f"    tau_plus={tau_plus}, tau_minus={tau_minus}")
            print(f"{'─'*70}")
            print(f"  Long-term protection:")
            print(f"    epsilon_lt={epsilon_lt}, gamma_lt={gamma_lt}, K_frz={K_frz}")
            print(f"{'─'*70}")
            print(f"  Codebook decorrelation:")
            print(f"    lambda_c={lambda_c}, top_r={top_r}")
            print(f"    reset_threshold={reset_threshold}")
            print(f"{'─'*70}")
            print(f"  Proximal lifting:")
            print(f"    lambda_prox={lambda_prox}")
            print(f"{'─'*70}")
            print(f"  Infra:")
            print(f"    total_steps={total_steps}, eps={eps}")
            print(f"    log_every={log_every}, efficiency_log_every={efficiency_log_every}")
            print(f"    centroid_snapshot_every={centroid_snapshot_every}")
            print(f"    centroid_snapshot_dir={centroid_snapshot_dir}")
            print(f"    projection_seed={projection_seed}, projection_dtype={projection_dtype}")
            print(f"{'═'*70}\n")

    # ──────────────────────────────────────────────────────────────────────────
    #  Task boundary: freeze centroids into long-term memory
    # ──────────────────────────────────────────────────────────────────────────
    def freeze_task_centroids(self, K_frz: Optional[int] = None):
        """
        Call at the end of each task. Freezes the top-K_frz most important
        centroids from each active codebook into the frozen memory bank.

        Importance criterion: ν_τ,k = N_j (EMA usage count), i.e. centroids
        that have been assigned the most gradient directions during the task
        are deemed most representative of task-critical subspaces. Importance
        weights are normalized to [0, 1] per codebook before freezing.
        """
        self._task_counter += 1
        K_frz_default = int(self.param_groups[0].get("K_frz", 32))
        K_frz = K_frz if K_frz is not None else K_frz_default

        for key, cb in self._codebooks.items():
            C = cb.c.size(0)
            k = min(K_frz, C)
            if k == 0:
                continue

            # ν_τ,k = EMA usage count N_j — most-assigned centroids are most
            # representative of task-critical gradient directions (see paper §4.5)
            importance, topk_idx = cb.N.topk(k)
            # Normalize ν to [0, 1] so γ_lt controls absolute protection strength
            importance = importance / (importance.max() + 1e-8)

            frozen_centroids = cb.c[topk_idx].clone().detach()
            # Ensure unit-norm
            frozen_centroids = frozen_centroids / (
                frozen_centroids.norm(dim=-1, keepdim=True) + 1e-8
            )

            cb.frozen_bank.append(FrozenCentroidSet(
                task_id=self._task_counter,
                centroids=frozen_centroids,
                importance=importance.clone().detach(),
            ))

        if not self._codebooks:
            return
        # Log summary
        total_frozen = sum(
            sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            for cb in self._codebooks.values()
        )
        print(f"[FOGO] Task {self._task_counter} complete. "
              f"Froze top-{K_frz} centroids per codebook. "
              f"Total frozen centroids: {total_frozen}")

    def get_frozen_bank_summary(self) -> Dict[str, dict]:
        """Return summary of frozen memory bank per codebook."""
        summary = {}
        for key, cb in self._codebooks.items():
            col_dim, row_dim, d, C, mt = key
            tag = self._shape_tag(col_dim, row_dim, mt)
            summary[tag] = {
                "n_tasks": len(cb.frozen_bank),
                "n_centroids_per_task": [fs.centroids.size(0) for fs in cb.frozen_bank],
                "total_frozen": sum(fs.centroids.size(0) for fs in cb.frozen_bank),
            }
        return summary

    # ──────────────────────────────────────────────────────────────────────────
    #  Centroid snapshot for T-SNE
    # ──────────────────────────────────────────────────────────────────────────
    def _save_centroid_snapshot(self):
        """Save current centroids + frozen bank for visualization.
        If centroid_snapshot_dir is set, also writes to disk immediately
        as centroids_step_{step}.pt so data survives crashes.
        """
        snapshot = {
            "step": self._step_count,
            "task_id": self._task_counter,
            "codebooks": {},
        }
        for key, cb in self._codebooks.items():
            col_dim, row_dim, d, C, mt = key
            tag = self._shape_tag(col_dim, row_dim, mt)
            entry = {
                "active_centroids": cb.c.detach().cpu().clone(),     # (C, d)
                "active_N":         cb.N.detach().cpu().clone(),     # (C,)
                "active_S":         cb.S.detach().cpu().clone(),     # (C, d)
                "r_bar":            cb.r_bar,                        # scalar
            }
            # Include frozen centroids
            if cb.frozen_bank:
                frozen_c_list = []
                frozen_task_ids = []
                frozen_importance = []
                for fs in cb.frozen_bank:
                    frozen_c_list.append(fs.centroids.detach().cpu())
                    frozen_task_ids.extend([fs.task_id] * fs.centroids.size(0))
                    frozen_importance.append(fs.importance.detach().cpu())
                entry["frozen_centroids"]  = torch.cat(frozen_c_list, dim=0)
                entry["frozen_task_ids"]   = frozen_task_ids
                entry["frozen_importance"] = torch.cat(frozen_importance, dim=0)
            snapshot["codebooks"][tag] = entry

        self._centroid_snapshots.append(snapshot)

        # Auto-save to disk if dir is configured
        if self._centroid_snapshot_dir is not None:
            import os
            path = os.path.join(
                self._centroid_snapshot_dir,
                f"centroids_step_{self._step_count}.pt",
            )
            torch.save(snapshot, path)

    def get_centroid_snapshots(self) -> List[dict]:
        """Return all saved centroid snapshots for T-SNE plotting."""
        return self._centroid_snapshots

    def save_centroid_snapshots(self, path: str):
        """Save centroid snapshots to disk."""
        torch.save(self._centroid_snapshots, path)

    # ──────────────────────────────────────────────────────────────────────────
    def _training_progress(self, group: dict) -> float:
        total_steps = group.get("total_steps", None)
        if total_steps is None or total_steps <= 0:
            return 0.0
        return min(1.0, self._step_count / float(total_steps))

    def _shape_tag(self, col_dim: int, row_dim: int, module_type: int = -1) -> str:
        raw  = f"{col_dim}x{row_dim}"
        name = self._shape_names.get(raw, raw)
        if self._param_module_types and module_type >= 0:
            suffix = "attn" if module_type == 0 else ("mlp" if module_type == 1 else f"mt{module_type}")
            return f"{name}.{suffix}"
        return name

    def _param_shape(self, p: Tensor) -> Tuple[int, int]:
        if p.ndim == 2:
            return p.size(0), p.size(1)
        elif p.ndim == 4:
            return p.size(0), p.size(1) * p.size(2) * p.size(3)
        else:
            raise ValueError(f"FOGO only supports ndim 2 or 4, got {p.ndim}.")

    def _get_or_create_codebook(
        self, row_dim: int, col_dim: int, group: dict, module_type: int = 0,
    ) -> CodebookState:
        C     = int(group["codebook_size"])
        d_req = int(group["proj_dim"])
        d     = min(row_dim, d_req)
        key   = (col_dim, row_dim, d, C, module_type)

        if key in self._codebooks:
            return self._codebooks[key]

        if (row_dim, d, module_type) in self._custom_projections:
            Pi = self._custom_projections[(row_dim, d, module_type)].to(self._device)
            if Pi.shape != (row_dim, d):
                raise ValueError(
                    f"custom_projections[{(row_dim, d, module_type)}] shape {Pi.shape}, "
                    f"expected {(row_dim, d)}.")
            Pi = Pi.to(self.projection_dtype)
        elif row_dim in self._projection_by_rowdim:
            Pi = self._projection_by_rowdim[row_dim].to(self._device)
            if Pi.shape != (row_dim, d):
                raise ValueError(f"Pi shape {Pi.shape}, expected {(row_dim, d)}.")
            Pi = Pi.to(self.projection_dtype)
        else:
            seed = (self.projection_seed + 1000003 * row_dim + 1009 * d
                    + 17 * C + 999983 * module_type)
            Pi = make_rademacher_projection(
                row_dim=row_dim, proj_dim=d, seed=int(seed),
                device=self._device, dtype=self.projection_dtype,
                world_size=self.world_size,
            )

        c = torch.empty(C, d, device=self._device, dtype=torch.float32)
        if self.world_size == 1:
            torch.nn.init.normal_(c)
        else:
            if dist.get_rank() == 0:
                torch.nn.init.normal_(c)
            dist.broadcast(c, src=0)
        c = c / (c.norm(dim=-1, keepdim=True) + 1e-8)

        # Always precompute (I + 2λM)⁻¹ for ProxLift — O(d³) once, d is small
        lam  = float(group["lambda_prox"])
        Pi_f = Pi.to(torch.float32)
        M    = Pi_f.T @ Pi_f
        I    = torch.eye(d, device=self._device, dtype=torch.float32)
        inv_I_2lM = torch.linalg.inv(I + 2.0 * lam * M)

        cb = CodebookState(
            c=c, S=c.clone(),
            N=torch.ones(C, device=self._device, dtype=torch.float32),
            Pi=Pi, inv_I_2lM=inv_I_2lM,
        )
        self._codebooks[key] = cb
        return cb

    # ──────────────────────────────────────────────────────────────────────────
    #  Phase 1: compute_update per param
    # ──────────────────────────────────────────────────────────────────────────
    def _compute_update(
        self,
        p:               Tensor,
        group:           dict,
        module_type:     int  = 0,
        collect_metrics: bool = False,
    ) -> Tuple[Tensor, Optional[dict], Tuple, Tensor]:
        """
        Full pipeline: dual streams → SLERP → angular-band filter →
        long-term protection → proximal lift.
        Returns: hat_O, metrics, cb_key, q
        """
        g = p.grad
        if g is None:
            raise RuntimeError("Found param with None grad.")
        if g.ndim not in (2, 4):
            raise ValueError(f"FOGO expects ndim 2 or 4, got {g.ndim}.")

        mu       = float(group["momentum"])
        mu_fast  = float(group["momentum_fast"])
        K_s      = int(group["ns_steps_slow"])
        K_f      = int(group["ns_steps_fast"])
        eps      = float(group["eps"])
        xi       = float(group["xi"])
        lam      = float(group["lambda_prox"])

        # Angular-band params
        epsilon_st  = float(group["epsilon_st"])
        gamma_hi    = float(group["gamma_hi"])
        gamma_st_min = float(group["gamma_st_min"])
        gamma_st_max = float(group["gamma_st_max"])
        lambda_hi   = float(group["lambda_hi"])
        beta_r      = float(group["beta_r"])
        kappa_val   = float(group["kappa"])
        tau_plus    = float(group["tau_plus"])
        tau_minus   = float(group["tau_minus"])

        # Long-term protection params
        epsilon_lt = float(group["epsilon_lt"])
        gamma_lt   = float(group["gamma_lt"])

        orig_shape = g.shape
        G  = g.view(g.size(0), -1).float() if g.ndim == 4 else g.float()
        st = self.state[p]

        # ── Step 1: Dual streams (Eq. 1–4) ──────────────────────────────────
        if "B" not in st:
            st["B"] = torch.zeros_like(G)
        B: Tensor = st["B"]
        B.mul_(mu).add_(G)
        O_s = zeropower_via_newtonschulz5(B, steps=K_s).float()

        if "B_fast" not in st:
            st["B_fast"] = torch.zeros_like(G)
        B_fast: Tensor = st["B_fast"]
        B_fast.mul_(mu_fast).add_(G)
        O_f = zeropower_via_newtonschulz5(B_fast, steps=K_f).float()

        m, n    = O_s.shape
        col_dim = m
        row_dim = n

        cb     = self._get_or_create_codebook(
            row_dim=row_dim, col_dim=col_dim, group=group, module_type=module_type,
        )
        cb_key = (col_dim, row_dim, int(cb.Pi.size(1)), int(group["codebook_size"]), module_type)
        Pi     = cb.Pi.to(torch.float32)
        d      = Pi.size(1)

        # Project into memory space (Eq. 4)
        o_s = O_s @ Pi  # (m, d)
        o_f = O_f @ Pi  # (m, d)

        # ── Step 2: Geodesic fusion (Eq. 5–10) ──────────────────────────────
        z = _slerp_blend(o_s, o_f, xi=xi, eps=eps)
        q = z / (z.norm(dim=-1, keepdim=True) + eps)

        # ── Step 4: Short-term angular-band filtering (Eq. 20–30) ───────────
        z_tilde, r_bar_new, gamma_st_t, band_metrics = _angular_band_filter(
            z=z, q=q, c=cb.c,
            epsilon_st=epsilon_st, gamma_hi=gamma_hi,
            gamma_st_min=gamma_st_min, gamma_st_max=gamma_st_max,
            lambda_hi=lambda_hi, beta_r=beta_r, kappa=kappa_val,
            r_bar_prev=cb.r_bar,
            tau_plus=tau_plus, tau_minus=tau_minus,
            eps=eps, collect_metrics=collect_metrics,
        )
        cb.r_bar = r_bar_new

        # ── Step 5: Long-term protection (Eq. 31–34) ────────────────────────
        z_bar, lt_metrics = _long_term_protect(
            z_tilde=z_tilde,
            frozen_bank=cb.frozen_bank,
            epsilon_lt=epsilon_lt, gamma_lt=gamma_lt,
            eps=eps, collect_metrics=collect_metrics,
        )

        # ── Step 6: ProxLift (Eq. 35–38) ────────────────────────────────────
        hat_O = _unproject(
            O_s=O_s, o_s=o_s, z_bar=z_bar,
            Pi=Pi, inv_I_2lM=cb.inv_I_2lM, lam=lam,
        )

        # ── Metrics ─────────────────────────────────────────────────────────
        metrics = None
        if collect_metrics:
            metrics = {}
            # Merge band and lt metrics
            if band_metrics:
                metrics.update(band_metrics)
            if lt_metrics:
                metrics.update(lt_metrics)

            C_size = cb.c.size(0)

            # Codebook–query alignment
            cos_zc   = q @ cb.c.T
            nearest  = cos_zc.max(dim=-1).values
            farthest = cos_zc.min(dim=-1).values
            metrics["codebook/nearest_cos_mean"]  = nearest.mean().item()
            metrics["codebook/nearest_cos_std"]   = nearest.std().item()
            metrics["codebook/farthest_cos_mean"] = farthest.mean().item()
            metrics["codebook/cos_spread_mean"]   = (nearest - farthest).mean().item()

            pos_frac_per_row = (cos_zc > 0).float().mean(dim=-1)
            metrics["codebook/pos_frac_mean"] = pos_frac_per_row.mean().item()
            metrics["codebook/pos_frac_std"]  = pos_frac_per_row.std().item()
            metrics["codebook/xi_base"]       = xi

            # Pairwise coherence
            c_u = cb.c
            sample_size = min(C_size, 256)
            if C_size > 256:
                idx = torch.randperm(C_size, device=c_u.device)[:256]
                c_u = c_u[idx]
            pw  = c_u @ c_u.T
            off = ~torch.eye(sample_size, dtype=torch.bool, device=c_u.device)
            metrics["codebook/pairwise_cos_mean"] = pw[off].mean().item()
            metrics["codebook/pairwise_cos_max"]  = pw[off].max().item()
            metrics["codebook/pairwise_cos_std"]  = pw[off].std().item()

            c_norms = cb.c.norm(dim=-1)
            metrics["codebook/centroid_norm_mean"] = c_norms.mean().item()
            metrics["codebook/centroid_norm_std"]  = c_norms.std().item()

            metrics["_hist/nearest_cos"]   = nearest.detach().cpu().float().numpy()
            metrics["_hist/pos_frac"]      = pos_frac_per_row.detach().cpu().float().numpy()
            metrics["_hist/centroid_norm"] = c_norms.detach().cpu().float().numpy()

            # Dynamics: correction effect
            O_s_norm        = O_s.norm()
            hat_O_norm      = hat_O.norm()
            correction_norm = (hat_O - O_s).norm()
            metrics["dynamics/correction_ratio"]   = (correction_norm / (O_s_norm + eps)).item()
            metrics["dynamics/hat_O_vs_O_s_ratio"] = (hat_O_norm / (O_s_norm + eps)).item()
            metrics["dynamics/hat_O_norm"]         = hat_O_norm.item()
            metrics["dynamics/B_norm"]             = B.norm().item()
            metrics["dynamics/B_fast_norm"]        = B_fast.norm().item()
            metrics["dynamics/O_s_norm"]           = O_s_norm.item()

            hat_O_flat = hat_O.reshape(m, -1)
            O_s_flat   = O_s.reshape(m, -1)
            dir_cos    = torch.nn.functional.cosine_similarity(hat_O_flat, O_s_flat, dim=-1)
            metrics["dynamics/dir_cos_hatO_Os_mean"] = dir_cos.mean().item()
            metrics["dynamics/dir_cos_hatO_Os_min"]  = dir_cos.min().item()
            metrics["_hist/dir_cos"] = dir_cos.detach().cpu().float().numpy()

            # Streams
            o_s_hat = o_s / (o_s.norm(dim=-1, keepdim=True) + eps)
            o_f_hat = o_f / (o_f.norm(dim=-1, keepdim=True) + eps)
            z_hat   = z / (z.norm(dim=-1, keepdim=True) + eps)
            cos_sf  = (o_s_hat * o_f_hat).sum(dim=-1)
            xi_eff_row  = (xi * (1.0 + cos_sf)).clamp(0.0, 1.0)
            slerp_cos   = (z_hat * o_s_hat).sum(dim=-1).clamp(-1, 1)
            slerp_angle = torch.acos(slerp_cos) * (180.0 / math.pi)
            fast_ratio  = (z - o_s).norm(dim=-1) / (o_s.norm(dim=-1) + eps)

            metrics["streams/cos_slow_fast_mean"]      = cos_sf.mean().item()
            metrics["streams/cos_slow_fast_std"]        = cos_sf.std().item()
            metrics["streams/xi_eff_mean"]             = xi_eff_row.mean().item()
            metrics["streams/xi_eff_min"]              = xi_eff_row.min().item()
            metrics["streams/xi_eff_max"]              = xi_eff_row.max().item()
            metrics["streams/slerp_angle_deg_mean"]    = slerp_angle.mean().item()
            metrics["streams/slerp_angle_deg_std"]     = slerp_angle.std().item()
            metrics["streams/fast_contrib_ratio_mean"] = fast_ratio.mean().item()
            metrics["streams/o_s_norm_mean"]           = o_s.norm(dim=-1).mean().item()
            metrics["streams/o_f_norm_mean"]           = o_f.norm(dim=-1).mean().item()
            metrics["streams/z_norm_mean"]             = z.norm(dim=-1).mean().item()
            metrics["streams/z_tilde_norm_mean"]       = z_tilde.norm(dim=-1).mean().item()
            metrics["streams/z_bar_norm_mean"]         = z_bar.norm(dim=-1).mean().item()
            metrics["_hist/cos_slow_fast"]      = cos_sf.detach().cpu().float().numpy()
            metrics["_hist/xi_eff"]             = xi_eff_row.detach().cpu().float().numpy()
            metrics["_hist/slerp_angle_deg"]    = slerp_angle.detach().cpu().float().numpy()
            metrics["_hist/fast_contrib_ratio"] = fast_ratio.detach().cpu().float().numpy()
            metrics["_hist/o_s_norm"]           = o_s.norm(dim=-1).detach().cpu().float().numpy()

            metrics["_meta/shape_tag"] = self._shape_tag(col_dim, row_dim, module_type)

            for k, v in _estimate_flops_per_param(m, n, d, C_size, K_s, K_f).items():
                metrics[k] = v

        return (hat_O.view(orig_shape) if g.ndim == 4 else hat_O,
                metrics, cb_key, q)

    # ──────────────────────────────────────────────────────────────────────────
    #  Phase 2: flush codebook updates
    # ──────────────────────────────────────────────────────────────────────────
    def _flush_codebook_updates(
        self,
        cb_accum:           Dict[Tuple, dict],
        use_dist:           bool,
        collect_cb_metrics: bool,
    ) -> None:
        import numpy as np

        for key, acc in cb_accum.items():
            cb              = self._codebooks[key]
            m_j_total       = acc["m_j"]
            s_j_total       = acc["s_j"]
            beta_ema        = acc["beta_ema"]
            eps             = acc["eps"]
            reset_threshold = acc["reset_threshold"]
            lambda_c        = acc["lambda_c"]
            top_r           = acc["top_r"]
            col_dim, row_dim, d, C_size, module_type = key
            shape_tag = self._shape_tag(col_dim, row_dim, module_type)

            if use_dist:
                dist.all_reduce(m_j_total, op=dist.ReduceOp.SUM)
                dist.all_reduce(s_j_total, op=dist.ReduceOp.SUM)

            # Bias-corrected EMA (Eq. 14–15)
            eff_beta = min(beta_ema, 1.0 - 1.0 / (self._step_count + 1))
            cb.S.mul_(eff_beta).add_(s_j_total, alpha=(1.0 - eff_beta))
            cb.N.mul_(eff_beta).add_(m_j_total, alpha=(1.0 - eff_beta))

            # Provisional centroid (Eq. 16)
            tilde_c = cb.S / (cb.N[:, None] + eps)

            # Decorrelation bias (Eq. 17–19)
            c_new, decor_shift_mean = _apply_decorrelation(
                tilde_c=tilde_c, c_prev=cb.c,
                lambda_c=lambda_c, top_r=top_r, eps=eps,
            )
            cb.c.copy_(c_new)

            # u_ema bias-corrected
            u_t        = (m_j_total > 0).float().mean().item()
            u_ema_beta = min(0.99, 1.0 - 1.0 / (self._step_count + 1))
            cb.u_ema   = u_ema_beta * cb.u_ema + (1.0 - u_ema_beta) * u_t

            # Centroid reset every 200 steps
            n_dead = 0
            freq_step_reset = 200

            if self._step_count % freq_step_reset == 0:
                dead_mask = cb.N < reset_threshold
                n_dead    = int(dead_mask.sum().item())
                if n_dead > 0:
                    dead_idx = dead_mask.nonzero(as_tuple=True)[0]
                    is_seed_source = (not use_dist) or (dist.get_rank() == 0)
                    seeds = torch.empty(n_dead, d, device=self._device, dtype=cb.c.dtype)

                    if is_seed_source:
                        z_units = acc["z_units"]
                        if z_units:
                            z_unit_all = torch.cat(z_units, dim=0)
                            perm   = torch.randperm(z_unit_all.size(0), device=z_unit_all.device)
                            n_pick = min(n_dead, z_unit_all.size(0))
                            seeds[:n_pick] = z_unit_all[perm[:n_pick]].to(cb.c.dtype)
                            if n_pick < n_dead:
                                rest = torch.randn(n_dead - n_pick, d,
                                                   device=self._device, dtype=cb.c.dtype)
                                seeds[n_pick:] = rest / (rest.norm(dim=-1, keepdim=True) + 1e-8)
                        else:
                            torch.nn.init.normal_(seeds)
                            seeds.div_(seeds.norm(dim=-1, keepdim=True) + 1e-8)

                    if use_dist:
                        dist.broadcast(seeds, src=0)

                    seeds = seeds / (seeds.norm(dim=-1, keepdim=True) + 1e-8)
                    cb.c[dead_idx] = seeds
                    cb.S[dead_idx] = seeds
                    cb.N[dead_idx] = 1.0

            cb.total_resets += n_dead

            if collect_cb_metrics:
                N_mean   = cb.N.mean()
                N_std    = cb.N.std()
                N_sorted = cb.N.sort().values
                n_c      = float(C_size)
                idx_arr  = torch.arange(1, C_size + 1, device=cb.N.device, dtype=torch.float32)
                gini     = (
                    2.0 * (idx_arr * N_sorted).sum() / (n_c * N_sorted.sum() + eps)
                    - (n_c + 1) / n_c
                ).item()
                step_assigned = m_j_total > 0
                thr           = reset_threshold
                ema_alive     = cb.N >= thr

                n_frozen_total = sum(fs.centroids.size(0) for fs in cb.frozen_bank)

                self._pending_cb_scalars[shape_tag] = {
                    "codebook/utilization":        u_t,
                    "codebook/u_ema":              cb.u_ema,
                    "codebook/step_assigned":      step_assigned.sum().item(),
                    "codebook/step_unassigned":    (~step_assigned).sum().item(),
                    "codebook/ema_alive":          ema_alive.sum().item(),
                    "codebook/ema_dead":           (~ema_alive).sum().item(),
                    "codebook/N_j_mean":           N_mean.item(),
                    "codebook/N_j_min":            cb.N.min().item(),
                    "codebook/N_j_max":            cb.N.max().item(),
                    "codebook/N_j_std":            N_std.item(),
                    "codebook/N_j_cv":             (N_std / (N_mean + eps)).item(),
                    "codebook/N_j_gini":           gini,
                    "codebook/n_dying":            ((cb.N >= thr) & (cb.N < thr * 3)).sum().item(),
                    "codebook/n_weak":             ((cb.N >= thr * 3) & (cb.N < N_mean)).sum().item(),
                    "codebook/n_strong":           (cb.N >= N_mean).sum().item(),
                    "codebook/resets_this_step":   n_dead,
                    "codebook/resets_total":        cb.total_resets,
                    "codebook/resets_rate":         n_dead / max(C_size, 1),
                    "codebook/decor_shift_mean":   decor_shift_mean,
                    "codebook/r_bar":              cb.r_bar,
                    "codebook/n_frozen_total":     n_frozen_total,
                    "codebook/n_frozen_tasks":     len(cb.frozen_bank),
                }

                self._pending_cb_hists[shape_tag] = {
                    "N_j": cb.N.detach().cpu().float().numpy(),
                }

    # ──────────────────────────────────────────────────────────────────────────
    def print_codebook_map(self):
        if not self._codebooks:
            print("No codebook yet.")
            return
        print(f"\n{'─'*85}")
        print(f"  FOGO v11 — Codebook Map ({len(self._codebooks)} codebooks)")
        print(f"{'─'*85}")
        print(f"  {'Tag':<22} {'Key (m,n,d,C,mt)':<36} {'u_ema':>7} {'resets':>7} {'frozen':>7}")
        print(f"{'─'*85}")
        for key, cb in sorted(self._codebooks.items()):
            col_dim, row_dim, d, C, mt = key
            tag = self._shape_tag(col_dim, row_dim, mt)
            n_frozen = sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            print(f"  {tag:<22}"
                  f" ({col_dim:>5},{row_dim:>5},{d:>4},{C:>4},{mt:>2})"
                  f"   {cb.u_ema:>7.3f} {cb.total_resets:>7} {n_frozen:>7}")
        print(f"{'─'*85}\n")

    # ──────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def step(self):
        import wandb
        import numpy as np

        self._step_count += 1
        use_dist = self.world_size > 1 and dist.is_available() and dist.is_initialized()

        log_every            = int(self.param_groups[0].get("log_every", 500))
        efficiency_log_every = int(self.param_groups[0].get("efficiency_log_every", 100))
        do_log               = (self._step_count % log_every == 0)
        do_efficiency        = (self._step_count % efficiency_log_every == 0)
        do_snapshot          = (self._step_count % self._centroid_snapshot_every == 0)

        if do_efficiency and self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self._device)
            torch.cuda.synchronize(self._device)
        t_start = time.monotonic()

        all_metrics: List[dict] = []

        for group in self.param_groups:
            lr        = float(group["lr"])
            wd        = float(group["weight_decay"])
            sig       = float(group["sigma"])
            beta_ema  = float(group["beta_ema"])
            eps       = float(group["eps"])
            rst_thr   = float(group["reset_threshold"])
            lambda_c  = float(group["lambda_c"])
            top_r     = int(group["top_r"])

            update_buffer       = group["update_buffer"]
            update_buffer_views = group["update_buffer_views"]
            params              = group["params"]

            cb_accum: Dict[Tuple, dict] = {}
            for p_pre in params:
                m_pre, n_pre = self._param_shape(p_pre)
                mt_pre       = self._param_module_types.get(id(p_pre), 0)
                cb_pre       = self._get_or_create_codebook(
                    row_dim=n_pre, col_dim=m_pre, group=group, module_type=mt_pre,
                )
                key_pre = (m_pre, n_pre, int(cb_pre.Pi.size(1)), int(group["codebook_size"]), mt_pre)
                if key_pre not in cb_accum:
                    C_pre, d_pre = key_pre[3], key_pre[2]
                    cb_accum[key_pre] = {
                        "m_j":             torch.zeros(C_pre,        device=self._device, dtype=torch.float32),
                        "s_j":             torch.zeros(C_pre, d_pre, device=self._device, dtype=torch.float32),
                        "z_units":         [],
                        "beta_ema":        beta_ema,
                        "eps":             eps,
                        "reset_threshold": rst_thr,
                        "lambda_c":        lambda_c,
                        "top_r":           top_r,
                    }

            def _accumulate(cb_key, q, _accum=cb_accum, _eps=eps,
                            _beta=beta_ema, _rst=rst_thr, _lc=lambda_c, _tr=top_r):
                if cb_key not in _accum:
                    C_f, d_f = cb_key[3], cb_key[2]
                    _accum[cb_key] = {
                        "m_j":             torch.zeros(C_f,      device=q.device, dtype=q.dtype),
                        "s_j":             torch.zeros(C_f, d_f, device=q.device, dtype=q.dtype),
                        "z_units":         [],
                        "beta_ema":        _beta,
                        "eps":             _eps,
                        "reset_threshold": _rst,
                        "lambda_c":        _lc,
                        "top_r":           _tr,
                    }
                acc    = _accum[cb_key]
                cb_ref = self._codebooks[cb_key]
                _kmeans_assign_stats(q, cb_ref.c, acc["m_j"], acc["s_j"])
                acc["z_units"].append(q.detach())

            # ── Single GPU ────────────────────────────────────────────────────
            if not use_dist:
                for p in params:
                    mt = self._param_module_types.get(id(p), 0)
                    hat_O, m_dict, cb_key, q = self._compute_update(
                        p, group, module_type=mt, collect_metrics=do_log,
                    )
                    if do_log and m_dict is not None:
                        all_metrics.append(m_dict)
                    _accumulate(cb_key, q)

                    # Parameter update (Eq. 39–40)
                    p.mul_(1.0 - lr * wd)
                    upd     = hat_O.to(p.dtype)
                    # γ_t = σ √(mn) / (‖Ô‖_F + ε)
                    m_p, _  = self._param_shape(p)
                    n_p     = p.numel() // m_p
                    gamma_t = sig * math.sqrt(float(m_p * n_p)) / upd.norm().clamp(min=1e-8)
                    p.add_(upd, alpha=-lr * gamma_t)

                self._flush_codebook_updates(cb_accum, use_dist=False, collect_cb_metrics=do_log)
                continue

            # ── Distributed ───────────────────────────────────────────────────
            handle:       Optional[object]       = None
            params_world: Optional[List[Tensor]] = None

            def apply_prev_block():
                nonlocal handle, params_world
                handle.wait()
                for p_w, u_w in zip(params_world, update_buffer_views):
                    p_w.mul_(1.0 - lr * wd)
                    upd      = u_w.view_as(p_w).to(p_w.dtype)
                    m_w, n_w = self._param_shape(p_w)
                    gamma_t  = sig * math.sqrt(float(m_w * n_w)) / upd.norm().clamp(min=1e-8)
                    p_w.add_(upd, alpha=-lr * gamma_t)

            for base_i in range(0, len(params), self.world_size):
                if base_i + self.rank < len(params):
                    p  = params[base_i + self.rank]
                    mt = self._param_module_types.get(id(p), 0)
                    hat_O, m_dict, cb_key, q = self._compute_update(
                        p, group, module_type=mt, collect_metrics=do_log,
                    )
                    if do_log and m_dict is not None:
                        all_metrics.append(m_dict)
                    _accumulate(cb_key, q)
                    u_flat = hat_O.flatten().to(update_buffer.dtype)
                else:
                    u_flat = update_buffer_views[self.rank]

                if base_i > 0:
                    apply_prev_block()
                handle       = dist.all_gather_into_tensor(update_buffer, u_flat, async_op=True)
                params_world = params[base_i: base_i + self.world_size]

            if handle is not None:
                apply_prev_block()

            self._flush_codebook_updates(cb_accum, use_dist=True, collect_cb_metrics=do_log)

        # ── Centroid snapshot for T-SNE ───────────────────────────────────────
        if do_snapshot and (not use_dist or self.rank == 0):
            self._save_centroid_snapshot()

        # ── Timing + memory ───────────────────────────────────────────────────
        if do_efficiency and self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        step_time = time.monotonic() - t_start
        self._step_times.append(step_time)
        peak_mem = torch.cuda.max_memory_allocated(self._device) if self._device.type == "cuda" else 0
        self._peak_mem_bytes.append(peak_mem)

        pending_scalars = dict(self._pending_cb_scalars)
        pending_hists   = dict(self._pending_cb_hists)
        self._pending_cb_scalars.clear()
        self._pending_cb_hists.clear()

        should_log = (do_log or do_efficiency) and (not use_dist or self.rank == 0)
        if not should_log:
            return

        log_dict = {"optimizer/step": self._step_count}

        if do_log:
            if all_metrics:
                META_KEYS   = {"_meta/shape_tag"}
                scalar_keys = [k for k in all_metrics[0]
                               if not k.startswith("_hist/") and k not in META_KEYS]
                hist_keys   = [k for k in all_metrics[0] if k.startswith("_hist/")]

                for k in scalar_keys:
                    vals = [m[k] for m in all_metrics if k in m]
                    if vals:
                        log_dict[k] = float(np.mean(vals))
                for k in hist_keys:
                    arrays = [m[k] for m in all_metrics if k in m]
                    if arrays:
                        log_dict[k.replace("_hist/", "hist/")] = wandb.Histogram(np.concatenate(arrays))

                cb_groups: Dict[str, List[dict]] = defaultdict(list)
                for m_dict in all_metrics:
                    cb_groups[m_dict.get("_meta/shape_tag", "unknown")].append(m_dict)
                for tag, group_ms in cb_groups.items():
                    for k in scalar_keys:
                        vals = [m[k] for m in group_ms if k in m]
                        if vals:
                            log_dict[f"{k}/{tag}"] = float(np.mean(vals))
                    for k in hist_keys:
                        arrays = [m[k] for m in group_ms if k in m]
                        if arrays:
                            log_dict[f"hist/{tag}/{k.replace('_hist/', '')}"] = wandb.Histogram(
                                np.concatenate(arrays))

            cb_scalar_overall: Dict[str, list] = defaultdict(list)
            for tag, scalar_data in pending_scalars.items():
                for k, v in scalar_data.items():
                    log_dict[f"{k}/{tag}"] = v
                    cb_scalar_overall[k].append(v)
            for k, vals in cb_scalar_overall.items():
                log_dict[k] = float(np.mean(vals))

            overall_N_j = []
            for tag, hist_data in pending_hists.items():
                for hk, arr in hist_data.items():
                    log_dict[f"hist/{tag}/{hk}"] = wandb.Histogram(arr)
                    overall_N_j.append(arr)
            if overall_N_j:
                log_dict["hist/N_j"] = wandb.Histogram(np.concatenate(overall_N_j))

            log_dict["codebook/num_active_codebooks"] = float(len(self._codebooks))
            log_dict["task/current_task_id"] = self._task_counter

        if do_efficiency:
            log_dict["efficiency/step_time_sec"]        = step_time
            log_dict["efficiency/step_time_ms"]         = step_time * 1000.0
            log_dict["efficiency/throughput_steps_sec"] = 1.0 / max(step_time, 1e-9)

            window       = min(len(self._step_times), efficiency_log_every)
            recent_times = self._step_times[-window:]
            log_dict["efficiency/avg_step_time_ms"] = float(np.mean(recent_times)) * 1000.0
            log_dict["efficiency/std_step_time_ms"] = float(np.std(recent_times)) * 1000.0
            log_dict["efficiency/p50_step_time_ms"] = float(np.median(recent_times)) * 1000.0
            log_dict["efficiency/p99_step_time_ms"] = float(np.percentile(recent_times, 99)) * 1000.0

            if self._device.type == "cuda":
                log_dict["efficiency/peak_memory_MB"]      = peak_mem / (1024 ** 2)
                log_dict["efficiency/peak_memory_GB"]      = peak_mem / (1024 ** 3)
                log_dict["efficiency/allocated_memory_MB"] = (
                    torch.cuda.memory_allocated(self._device) / (1024 ** 2))
                log_dict["efficiency/reserved_memory_MB"]  = (
                    torch.cuda.memory_reserved(self._device) / (1024 ** 2))

            total_params = total_state_numel = 0
            for grp in self.param_groups:
                for p_e in grp["params"]:
                    total_params += p_e.numel()
                    for v in self.state.get(p_e, {}).values():
                        if isinstance(v, Tensor):
                            total_state_numel += v.numel() * v.element_size()
            log_dict["efficiency/total_params"]    = total_params
            log_dict["efficiency/state_memory_MB"] = total_state_numel / (1024 ** 2)

            codebook_mem = sum(
                sum(t.numel() * t.element_size() for t in [cb.c, cb.S, cb.N, cb.Pi])
                + (cb.inv_I_2lM.numel() * cb.inv_I_2lM.element_size()
                   if cb.inv_I_2lM is not None else 0)
                for cb in self._codebooks.values()
            )
            # Include frozen bank memory
            frozen_mem = sum(
                sum(
                    fs.centroids.numel() * fs.centroids.element_size()
                    + fs.importance.numel() * fs.importance.element_size()
                    for fs in cb.frozen_bank
                )
                for cb in self._codebooks.values()
            )
            log_dict["efficiency/codebook_memory_MB"] = codebook_mem / (1024 ** 2)
            log_dict["efficiency/frozen_memory_MB"]   = frozen_mem / (1024 ** 2)
            log_dict["efficiency/total_fogo_memory_MB"] = (codebook_mem + frozen_mem) / (1024 ** 2)

            if all_metrics and "flops/total" in all_metrics[0]:
                total_flops = sum(m.get("flops/total", 0) for m in all_metrics)
                log_dict["efficiency/total_flops_per_step"] = total_flops
                log_dict["efficiency/tflops_per_step"]      = total_flops / 1e12
                log_dict["efficiency/tflops_per_sec"]       = total_flops / 1e12 / max(step_time, 1e-9)
                for fk in ["flops/ns_slow", "flops/ns_fast", "flops/projection",
                           "flops/slerp", "flops/kmeans", "flops/band_filter", "flops/unproject"]:
                    vals = [m[fk] for m in all_metrics if fk in m]
                    if vals:
                        tf = sum(vals)
                        log_dict[f"efficiency/{fk}_total"] = tf
                        log_dict[f"efficiency/{fk}_pct"]   = 100.0 * tf / max(total_flops, 1)

            log_dict["_hist/step_times_ms"] = wandb.Histogram([t * 1000 for t in recent_times])

        wandb.log(log_dict, step=self._step_count)
