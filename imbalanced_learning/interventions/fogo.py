import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

import hashlib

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
    c: Tensor,
    scores: Tensor,
    k: int,
    diversity_threshold: float = 0.85,
    eps: float = 1e-8,
) -> Tensor:
    C = c.size(0)
    k = min(k, C)

    c_norm = c / (c.norm(dim=-1, keepdim=True) + eps)
    ranked = torch.argsort(scores, descending=True).tolist()

    selected = []
    for idx in ranked:
        if len(selected) == 0:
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
    eps: float = 1e-8,
) -> Tensor:
    c_norm = c / (c.norm(dim=-1, keepdim=True) + eps)

    usage = N.float() / (N.float().sum() + eps)
    usage = _normalise_score(usage, eps)

    sim = c_norm @ c_norm.T
    sim = sim.clone()
    sim.fill_diagonal_(-2.0)

    nearest = sim.max(dim=-1).values.clamp(-1.0, 1.0)
    uniqueness = (1.0 - nearest) / 2.0
    uniqueness = _normalise_score(uniqueness, eps)

    importance = usage * uniqueness

    if c_start is None:
        drift = torch.zeros_like(importance)
    else:
        c0 = c_start / (c_start.norm(dim=-1, keepdim=True) + eps)
        drift = (c_norm - c0).norm(dim=-1).float()
        drift = _normalise_score(drift, eps)

    if strategy == "importance":
        score = importance
    elif strategy == "drift":
        score = drift if c_start is not None else importance
    elif strategy == "hybrid":
        score = usage_weight * importance + drift_weight * drift
    else:
        raise ValueError(f"Unknown cb_compress_strategy={strategy!r}")

    return score.clamp_min(0.0)

# ══════════════════════════════════════════════════════════════════════════════
#  Newton–Schulz5 / Projections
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


def make_rademacher_projection(
    row_dim: int,
    proj_dim: int,
    seed: int,
    device,
    dtype: torch.dtype = torch.float16,
) -> Tensor:
    Pi = torch.empty(row_dim, proj_dim, device=device, dtype=dtype)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    Pi.bernoulli_(0.5, generator=gen).mul_(2.0).sub_(1.0).mul_(1.0 / math.sqrt(proj_dim))
    return Pi


# ══════════════════════════════════════════════════════════════════════════════
#  Dataclasses
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class FrozenCentroidSet:
    task_id: int
    centroids: Tensor
    importance: Tensor

@dataclass
class CodebookState:
    c: Tensor
    S: Tensor
    N: Tensor
    Pi: Tensor
    inv_I_2lM: Tensor
    u_ema: float = 0.0
    total_resets: int = 0
    frozen_bank: List[FrozenCentroidSet] = field(default_factory=list)
    r_bar: float = 0.0
    c_start: Optional[Tensor] = None

# ══════════════════════════════════════════════════════════════════════════════
#  Core helpers
# ══════════════════════════════════════════════════════════════════════════════

def _slerp_blend(o_s: Tensor, o_f: Tensor, xi: float, eps: float) -> Tensor:
    """
    Adaptive SLERP:
      conflict cos=-1 -> xi_eff=0
      orthog   cos= 0 -> xi_eff=xi
      align    cos=+1 -> xi_eff=2xi
    """
    bar_s = o_s / (o_s.norm(dim=-1, keepdim=True) + eps)
    bar_f = o_f / (o_f.norm(dim=-1, keepdim=True) + eps)
    cos_sf = (bar_f * bar_s).sum(dim=-1, keepdim=True).clamp(-1 + eps, 1 - eps)
    theta = torch.acos(cos_sf)
    xi_eff = (xi * (1.0 + cos_sf)).clamp(0.0, 1.0)
    xi_t = xi_eff * theta
    perp = bar_f - cos_sf * bar_s
    perp_n = perp.norm(dim=-1, keepdim=True)
    u = torch.where(perp_n > 1e-3, perp / (perp_n + eps), torch.zeros_like(perp))
    return o_s.norm(dim=-1, keepdim=True) * (
        torch.cos(xi_t) * bar_s + torch.sin(xi_t) * u
    )


def _kmeans_assign_stats(o: Tensor, c: Tensor, m_j_out: Tensor, s_j_out: Tensor) -> Tensor:
    """Safe nearest-centroid assignment for codebook EMA statistics."""
    eps = 1e-8

    # Sanitise inputs to avoid CUDA-side scatter/gather asserts after NaN/Inf.
    o = torch.nan_to_num(o.float(), nan=0.0, posinf=0.0, neginf=0.0)
    c = torch.nan_to_num(c.float(), nan=0.0, posinf=0.0, neginf=0.0)
    c = c / (c.norm(dim=-1, keepdim=True) + eps)

    C = c.size(0)
    if m_j_out.numel() != C or s_j_out.size(0) != C:
        raise RuntimeError(
            f"Codebook accumulator shape mismatch: "
            f"m_j={tuple(m_j_out.shape)}, s_j={tuple(s_j_out.shape)}, C={C}. "
            f"For layer-wise keys use C=key[4], d=key[3]."
        )

    assign = (o @ c.T).argmax(dim=-1).long()
    assign = assign.clamp_(0, C - 1)

    m_j_out.scatter_add_(0, assign, torch.ones_like(assign, dtype=m_j_out.dtype))
    s_j_out.scatter_add_(0, assign.unsqueeze(1).expand(-1, o.size(1)), o.to(s_j_out.dtype))
    return assign


def _apply_decorrelation(
    tilde_c: Tensor,
    c_prev: Tensor,
    lambda_c: float,
    top_r: int,
    eps: float,
) -> Tuple[Tensor, float]:
    tilde_c = torch.nan_to_num(tilde_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
    c_prev = torch.nan_to_num(c_prev.float(), nan=0.0, posinf=0.0, neginf=0.0)
    c_prev = c_prev / (c_prev.norm(dim=-1, keepdim=True) + eps)

    if lambda_c == 0.0 or top_r == 0:
        raw = tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps)
        raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        raw = raw / (raw.norm(dim=-1, keepdim=True) + eps)
        return raw, 0.0

    C, d = tilde_c.shape
    tilde_n = tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps)
    tilde_n = torch.nan_to_num(tilde_n, nan=0.0, posinf=0.0, neginf=0.0)

    sim = tilde_n @ c_prev.T
    sim = torch.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
    sim.fill_diagonal_(0.0)

    r = min(top_r, C - 1)
    if r <= 0:
        raw = tilde_c / (tilde_c.norm(dim=-1, keepdim=True) + eps)
        raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        raw = raw / (raw.norm(dim=-1, keepdim=True) + eps)
        return raw, 0.0

    _, topr_idx = sim.abs().topk(r, dim=-1)
    sim_topr = sim.gather(1, topr_idx)
    c_topr = c_prev[topr_idx.reshape(-1)].reshape(C, r, d)
    r_j = (sim_topr.unsqueeze(-1) * c_topr).sum(dim=1)

    shifted = tilde_c - lambda_c * r_j
    c_new = shifted / (shifted.norm(dim=-1, keepdim=True) + eps)
    c_new = torch.nan_to_num(c_new, nan=0.0, posinf=0.0, neginf=0.0)
    c_new = c_new / (c_new.norm(dim=-1, keepdim=True) + eps)
    decor_shift_mean = (lambda_c * r_j).norm(dim=-1).mean().item()
    return c_new, decor_shift_mean


def _angular_band_filter(
    z: Tensor,
    q: Tensor,
    c: Tensor,
    epsilon_st: float,
    gamma_hi: float,
    gamma_st_min: float,
    gamma_st_max: float,
    lambda_hi: float,
    beta_r: float,
    kappa: float,
    r_bar_prev: float,
    tau_plus: float,
    tau_minus: float,
    eps: float,
    collect_metrics: bool = False,
) -> Tuple[Tensor, float, float, Optional[dict]]:
    metrics = {} if collect_metrics else None
    m, d = z.shape
    C = c.size(0)

    cos = q @ c.T
    safe_mask = cos.abs() <= epsilon_st
    hi_mask = cos > epsilon_st
    conf_mask = cos < -epsilon_st

    hi_logits = cos.masked_fill(~hi_mask, -1e9)
    hi_weights = torch.softmax(hi_logits * tau_plus, dim=-1)
    hi_weights = hi_weights * hi_mask.float()

    dot = z @ c.T
    z_hi = (hi_weights * dot) @ c

    conf_logits = (-cos).masked_fill(~conf_mask, -1e9)
    conf_weights = torch.softmax(conf_logits * tau_minus, dim=-1)
    conf_weights = conf_weights * conf_mask.float()
    z_conf = (conf_weights * dot) @ c

    z_norm = z.norm(dim=-1)
    z_hi_norm = z_hi.norm(dim=-1)
    z_conf_norm = z_conf.norm(dim=-1)

    r_i = (z_conf_norm + lambda_hi * z_hi_norm) / (z_norm + eps)
    r_t = r_i.mean().item()
    r_bar_new = beta_r * r_bar_prev + (1.0 - beta_r) * r_t
    gamma_st_t = gamma_st_min + (gamma_st_max - gamma_st_min) * (r_bar_new / (r_bar_new + kappa))

    z_tilde = z - gamma_hi * z_hi - gamma_st_t * z_conf

    if collect_metrics:
        n_hi_per_sample = hi_mask.float().sum(dim=-1)
        n_conf_per_sample = conf_mask.float().sum(dim=-1)
        n_safe_per_sample = safe_mask.float().sum(dim=-1)
        z_tilde_norm = z_tilde.norm(dim=-1)
        cos_z_ztilde = (
            (z / (z_norm.unsqueeze(-1) + eps)) *
            (z_tilde / (z_tilde_norm.unsqueeze(-1) + eps))
        ).sum(dim=-1)

        metrics.update({
            "band/n_hi_mean": n_hi_per_sample.mean().item(),
            "band/n_conf_mean": n_conf_per_sample.mean().item(),
            "band/n_safe_mean": n_safe_per_sample.mean().item(),
            "band/frac_hi": n_hi_per_sample.mean().item() / C,
            "band/frac_conf": n_conf_per_sample.mean().item() / C,
            "band/frac_safe": n_safe_per_sample.mean().item() / C,
            "band/z_hi_norm_mean": z_hi_norm.mean().item(),
            "band/z_conf_norm_mean": z_conf_norm.mean().item(),
            "band/z_hi_ratio_mean": (z_hi_norm / (z_norm + eps)).mean().item(),
            "band/z_conf_ratio_mean": (z_conf_norm / (z_norm + eps)).mean().item(),
            "band/r_i_mean": r_t,
            "band/r_i_std": r_i.std().item(),
            "band/r_bar": r_bar_new,
            "band/gamma_st_t": gamma_st_t,
            "band/gamma_hi": gamma_hi,
            "band/z_tilde_norm_mean": z_tilde_norm.mean().item(),
            "band/deflation_ratio": (z_tilde_norm / (z_norm + eps)).mean().item(),
            "band/cos_z_ztilde_mean": cos_z_ztilde.mean().item(),
            "band/cos_z_ztilde_min": cos_z_ztilde.min().item(),
            "_hist/n_hi_per_sample": n_hi_per_sample.detach().cpu().float().numpy(),
            "_hist/n_conf_per_sample": n_conf_per_sample.detach().cpu().float().numpy(),
            "_hist/n_safe_per_sample": n_safe_per_sample.detach().cpu().float().numpy(),
            "_hist/r_i": r_i.detach().cpu().float().numpy(),
            "_hist/cos_z_ztilde": cos_z_ztilde.detach().cpu().float().numpy(),
        })

    return z_tilde, r_bar_new, gamma_st_t, metrics

def _long_term_protect(
    z_tilde: Tensor,
    frozen_bank: List[FrozenCentroidSet],
    epsilon_lt: float,
    gamma_lt: float,
    eps: float,
    collect_metrics: bool = False,
    replay_enable: bool = False,
    replay_batch_size: int = 8,
    replay_strength: float = 0.05,
    replay_rho: float = 5.0,
    replay_trigger_only: bool = False,
    replay_min_cos: float = 0.0,
) -> Tuple[Tensor, Optional[dict]]:
    metrics = {} if collect_metrics else None

    if not frozen_bank:
        if collect_metrics:
            metrics.update({
                "lt/n_frozen_total": 0,
                "lt/n_active_mean": 0.0,
                "lt/protection_norm": 0.0,
                "lt/deflation_ratio": 1.0,
                "replay/batch_size": 0.0,
                "replay/replay_norm": 0.0,
                "replay/replay_ratio": 0.0,
            })
        return z_tilde, metrics

    all_centroids = torch.cat([fs.centroids for fs in frozen_bank], dim=0)
    all_importance = torch.cat([fs.importance for fs in frozen_bank], dim=0)
    all_task_ids = torch.tensor(
        [fs.task_id for fs in frozen_bank for _ in range(fs.centroids.size(0))],
        device=all_centroids.device,
        dtype=torch.long,
    )
    K_total = all_centroids.size(0)

    z_tilde_norm = z_tilde.norm(dim=-1, keepdim=True)
    q_tilde = z_tilde / (z_tilde_norm + eps)

    cos_lt = q_tilde @ all_centroids.T
    active_mask = cos_lt.abs() > epsilon_lt

    # ----- core long-term protection -----
    dot_zt_c = z_tilde @ all_centroids.T
    w = active_mask.float() * all_importance.unsqueeze(0)
    P_z = (w * dot_zt_c) @ all_centroids
    z_bar = z_tilde - gamma_lt * P_z

    # ----- optional orthogonal replay -----
    z_rep = torch.zeros_like(z_tilde)
    sampled_task_count = 0.0
    replay_should_run = replay_enable and replay_strength > 0.0 and replay_batch_size > 0

    if replay_should_run:
        k_rep = min(int(replay_batch_size), K_total)

        sample_probs = all_importance.clamp_min(1e-8)
        sample_probs = sample_probs / sample_probs.sum()

        sample_idx = torch.multinomial(sample_probs, num_samples=k_rep, replacement=False)
        c_rep = all_centroids[sample_idx]
        imp_rep = all_importance[sample_idx]
        task_rep = all_task_ids[sample_idx]

        sampled_task_count = float(task_rep.unique().numel())

        if replay_trigger_only:
            trigger_mask = cos_lt.abs().max(dim=-1).values > max(epsilon_lt, replay_min_cos)
        else:
            trigger_mask = torch.ones(z_tilde.size(0), device=z_tilde.device, dtype=torch.bool)

        cos_rep = q_tilde @ c_rep.T
        logits = replay_rho * (imp_rep.unsqueeze(0) * cos_rep.abs())
        a = torch.softmax(logits, dim=-1)

        # old-memory replay direction
        coeff = z_tilde @ c_rep.T
        z_rep_raw = (a * coeff) @ c_rep

        # orthogonal replay: only inject missing component wrt protected update
        z_ref = z_bar / (z_bar.norm(dim=-1, keepdim=True) + eps)
        proj = (z_rep_raw * z_ref).sum(dim=-1, keepdim=True) * z_ref
        z_rep = z_rep_raw - proj
        z_rep = z_rep * trigger_mask.unsqueeze(-1).float()

    z_final = (1.0 - replay_strength) * z_bar + replay_strength * z_rep

    if collect_metrics:
        n_active_per_sample = active_mask.float().sum(dim=-1)
        P_z_norm = P_z.norm(dim=-1)
        z_bar_norm = z_bar.norm(dim=-1)
        z_rep_norm = z_rep.norm(dim=-1)
        z_final_norm = z_final.norm(dim=-1)

        cos_before_after = (
            (z_tilde / (z_tilde_norm + eps)) *
            (z_bar / (z_bar_norm.unsqueeze(-1) + eps))
        ).sum(dim=-1)

        cos_after_replay = (
            (z_bar / (z_bar_norm.unsqueeze(-1) + eps)) *
            (z_final / (z_final_norm.unsqueeze(-1) + eps))
        ).sum(dim=-1)

        metrics.update({
            "lt/n_frozen_total": K_total,
            "lt/n_frozen_tasks": len(frozen_bank),
            "lt/n_active_mean": n_active_per_sample.mean().item(),
            "lt/n_active_max": n_active_per_sample.max().item(),
            "lt/frac_active": n_active_per_sample.mean().item() / max(K_total, 1),
            "lt/protection_norm": P_z_norm.mean().item(),
            "lt/deflation_ratio": (z_bar_norm / (z_tilde_norm.squeeze(-1) + eps)).mean().item(),
            "lt/gamma_lt": gamma_lt,
            "lt/epsilon_lt": epsilon_lt,
            "lt/cos_before_after_mean": cos_before_after.mean().item(),
            "lt/cos_before_after_min": cos_before_after.min().item(),

            "replay/enabled": float(replay_enable),
            "replay/batch_size": float(min(replay_batch_size, K_total)),
            "replay/strength": replay_strength,
            "replay/rho": replay_rho,
            "replay/n_sampled_tasks": sampled_task_count,
            "replay/replay_norm": z_rep_norm.mean().item(),
            "replay/replay_ratio": (z_rep_norm / (z_tilde_norm.squeeze(-1) + eps)).mean().item(),
            "replay/final_ratio": (z_final_norm / (z_tilde_norm.squeeze(-1) + eps)).mean().item(),
            "replay/cos_after_replay_mean": cos_after_replay.mean().item(),
            "replay/cos_after_replay_min": cos_after_replay.min().item(),

            "_hist/n_active_lt": n_active_per_sample.detach().cpu().float().numpy(),
            "_hist/cos_before_after": cos_before_after.detach().cpu().float().numpy(),
            "_hist/replay_ratio": (z_rep_norm / (z_tilde_norm.squeeze(-1) + eps)).detach().cpu().float().numpy(),
        })

    return z_final, metrics

def _unproject(
    O_s: Tensor,
    o_s: Tensor,
    z_bar: Tensor,
    Pi: Tensor,
    inv_I_2lM: Tensor,
    lam: float,
) -> Tensor:
    delta = z_bar - o_s
    u = (2.0 * lam) * (delta @ inv_I_2lM)
    return O_s + u @ Pi.T


# ══════════════════════════════════════════════════════════════════════════════
#  Param grouping helpers
# ══════════════════════════════════════════════════════════════════════════════

def get_fogo_param_groups_resnet18(model):
    """
    Returns:
        backbone_fogo_params: 2D/4D backbone tensors managed by FOGO_backbone
        head_fogo_params:     2D/4D head tensors managed by FOGO_head
        adam_params:          1D/bias/norm tensors managed by AdamW_aux
        backbone_pmt/plk:     module type + layer-key maps for backbone FOGO
        head_pmt/plk:         module type + layer-key maps for head FOGO
    """
    backbone_fogo_params, head_fogo_params, adam_params = [], [], []
    backbone_pmt, backbone_plk = {}, {}
    head_pmt, head_plk = {}, {}

    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            backbone_fogo_params.append(p)
            if p.ndim == 4:
                mt = 1 if (p.size(2) == 1 and p.size(3) == 1) else 0
            else:
                mt = 1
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
            if p.ndim == 2 and any(kw in name for kw in attn_kws):
                mt = 0
            else:
                mt = 1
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

# ══════════════════════════════════════════════════════════════════════════════
#  FOGO v11 for vision (single device)
# ══════════════════════════════════════════════════════════════════════════════

class FOGO(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        param_module_types: Optional[Dict[int, int]] = None,
        param_layer_keys: Optional[Dict[int, str]] = None,
        lr: float = 0.02,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        momentum_fast: float = 0.15,
        ns_steps_slow: int = 5,
        ns_steps_fast: int = 5,
        codebook_size: int = 128,
        proj_dim: int = 256,
        projection_seed: int = 42,
        projection_dtype: torch.dtype = torch.float16,
        beta_ema: float = 0.97,
        epsilon_st: float = 0.15,
        gamma_hi: float = 0.01,
        gamma_st_min: float = 0.15,
        gamma_st_max: float = 0.60,
        lambda_hi: float = 0.10,
        beta_r: float = 0.95,
        kappa: float = 0.20,
        tau_plus: float = 1.0,
        tau_minus: float = 1.0,
        epsilon_lt: float = 0.05,
        gamma_lt: float = 0.80,
        K_frz: int = 32,
        lambda_c: float = 0.075,
        top_r: int = 4,
        lambda_prox: float = 1.0,
        xi: float = 0.3,
        reset_threshold: float = 0.1,
        reset_every: int = 200,
        eps: float = 1e-6,
        update_scale: float = 0.05,
        log_every: int = 100,
        centroid_snapshot_every: int = 10_000,
        centroid_snapshot_dir: Optional[str] = None,
        task_id: int = 0,
        sigma: Optional[float] = None,
        alpha_attract: Optional[float] = None,
        gamma_repulse: Optional[float] = None,
        top_k_plus: Optional[float] = None,
        top_k_minus: Optional[float] = None,
        rho: Optional[float] = None,
        proximal: Optional[bool] = None,
        cb_keep_ratio: Optional[float] = None,
        gpm_rank: Optional[int] = None,
        codebook_state_dict: Optional[Dict] = None,

        replay_enable: bool = False,
        replay_batch_size: int = 8,
        replay_strength: float = 0.05,
        replay_rho: float = 5.0,
        replay_trigger_only: bool = False,
        replay_min_cos: float = 0.00,

        cb_compress_strategy: str = "importance",
        cb_usage_weight: float = 1.0,
        cb_uniqueness_weight: float = 1.0,
        cb_drift_weight: float = 1.0,
    ):
        params = list(params)
        if not params:
            raise ValueError("FOGO: empty params.")

        self._device = params[0].device
        self._param_module_types = param_module_types or {}
        self._param_layer_keys = param_layer_keys or {}
        self.projection_seed = int(projection_seed)
        self.projection_dtype = projection_dtype
        self._codebooks: Dict[Tuple, CodebookState] = {}
        self._task_counter = int(task_id)
        self._centroid_snapshots: List[dict] = []
        self._centroid_snapshot_every = centroid_snapshot_every
        self._centroid_snapshot_dir = centroid_snapshot_dir
        self._step_count = 0
        self._step_times: List[float] = []
        self._peak_mem_bytes: List[int] = []

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            momentum_fast=momentum_fast,
            ns_steps_slow=ns_steps_slow,
            ns_steps_fast=ns_steps_fast,
            codebook_size=codebook_size,
            proj_dim=proj_dim,
            beta_ema=beta_ema,
            epsilon_st=epsilon_st,
            gamma_hi=gamma_hi,
            gamma_st_min=gamma_st_min,
            gamma_st_max=gamma_st_max,
            lambda_hi=lambda_hi,
            beta_r=beta_r,
            kappa=kappa,
            tau_plus=tau_plus,
            tau_minus=tau_minus,
            epsilon_lt=epsilon_lt,
            gamma_lt=gamma_lt,
            K_frz=K_frz,
            lambda_c=lambda_c,
            top_r=top_r,
            lambda_prox=lambda_prox,
            xi=xi,
            reset_threshold=reset_threshold,
            reset_every=reset_every,
            eps=eps,
            update_scale=update_scale,
            log_every=log_every,

            replay_enable=replay_enable,
            replay_batch_size=replay_batch_size,
            replay_strength=replay_strength,
            replay_rho=replay_rho,
            replay_trigger_only=replay_trigger_only,
            replay_min_cos=replay_min_cos,

            cb_compress_strategy=cb_compress_strategy,
            cb_usage_weight=cb_usage_weight,
            cb_uniqueness_weight=cb_uniqueness_weight,
            cb_drift_weight=cb_drift_weight,
        )
        super().__init__(params, defaults)

        if codebook_state_dict is not None:
            self.load_codebook_state_dict(codebook_state_dict)

    def set_task(self, task_id: int) -> None:
        self._task_counter = int(task_id)
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p].pop("B", None)
                self.state[p].pop("B_fast", None)
        total_frozen = sum(
            sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            for cb in self._codebooks.values()
        )
        print(f"[FOGO v11] set_task({task_id})  frozen_total={total_frozen}")

    def begin_task_snapshot(self) -> None:
        for cb in self._codebooks.values():
            cb.c_start = cb.c.clone().detach()

    def freeze_task_centroids(self, K_frz: Optional[int] = None) -> None:
        K_frz_default = int(self.param_groups[0].get("K_frz", 32))
        K_frz = K_frz if K_frz is not None else K_frz_default

        for _, cb in self._codebooks.items():
            C = cb.c.size(0)
            k = min(K_frz, C)
            if k == 0:
                continue

            group0 = self.param_groups[0]
            strategy = group0.get("cb_compress_strategy", "importance")

            scores = _centroid_freeze_scores(
                cb.c,
                cb.N,
                c_start=cb.c_start,
                strategy=strategy,
                usage_weight=float(group0.get("cb_usage_weight", 1.0)),
                uniqueness_weight=float(group0.get("cb_uniqueness_weight", 1.0)),
                drift_weight=float(group0.get("cb_drift_weight", 1.0)),
                eps=1e-8,
            )

            topk_idx = _select_diverse_topk(
                c=cb.c,
                scores=scores,
                k=k,
                diversity_threshold=0.85,
                eps=1e-8,
            )

            importance = scores[topk_idx]
            if importance.sum() <= 1e-8 or not torch.isfinite(importance).all():
                importance = torch.ones_like(importance) / max(importance.numel(), 1)
            else:
                importance = importance / (importance.sum() + 1e-8)

            frozen_centroids = cb.c[topk_idx].clone().detach()
            frozen_centroids = frozen_centroids / (
                frozen_centroids.norm(dim=-1, keepdim=True) + 1e-8
            )

            cb.frozen_bank.append(FrozenCentroidSet(
                task_id=self._task_counter,
                centroids=frozen_centroids,
                importance=importance.clone().detach(),
            ))

        total_frozen = sum(
            sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            for cb in self._codebooks.values()
        )
        print(
            f"[FOGO v11] task {self._task_counter} complete. "
            f"Froze top-{K_frz} diverse-{strategy} per codebook. "
            f"Total frozen={total_frozen}"
        )

    def freeze_current_codebooks(self) -> None:
        self.freeze_task_centroids()

    def get_frozen_bank_summary(self) -> Dict[str, dict]:
        out = {}
        for key, cb in self._codebooks.items():
            layer_key, col_dim, row_dim, d, C, mt = key
            safe_layer = layer_key.replace(".", "_").replace("/", "_")
            tag = f"{safe_layer}_shape_{col_dim}x{row_dim}_mt{mt}"
            out[tag] = {
                "n_tasks": len(cb.frozen_bank),
                "n_centroids_per_task": [fs.centroids.size(0) for fs in cb.frozen_bank],
                "total_frozen": sum(fs.centroids.size(0) for fs in cb.frozen_bank),
            }
        return out

    def _param_shape(self, p: Tensor) -> Tuple[int, int]:
        if p.ndim == 2:
            return p.size(0), p.size(1)
        if p.ndim == 4:
            return p.size(0), p.size(1) * p.size(2) * p.size(3)
        raise ValueError(f"FOGO only supports ndim 2 or 4, got {p.ndim}.")

    def _get_or_create_codebook(
        self,
        row_dim: int,
        col_dim: int,
        group: dict,
        mt: int = 0,
        layer_key: str = "",
    ) -> Tuple[Tuple, CodebookState]:
        C = int(group["codebook_size"])
        d = min(row_dim, int(group["proj_dim"]))

        if layer_key == "":
            layer_key = f"unknown_{col_dim}x{row_dim}_mt{mt}"

        layer_hash = _stable_layer_hash(layer_key)

        # layer-wise codebook key
        key = (layer_key, col_dim, row_dim, d, C, mt)

        if key in self._codebooks:
            return key, self._codebooks[key]

        seed = (
            self.projection_seed
            + 1000003 * row_dim
            + 1009 * d
            + 17 * C
            + 999983 * mt
            + layer_hash
        )

        Pi = make_rademacher_projection(
            row_dim,
            d,
            int(seed),
            self._device,
            self.projection_dtype,
        )

        c = torch.empty(C, d, device=self._device, dtype=torch.float32)
        torch.nn.init.normal_(c)
        c = c / (c.norm(dim=-1, keepdim=True) + 1e-8)

        lam = float(group["lambda_prox"])
        Pi_f = Pi.to(torch.float32)
        M = Pi_f.T @ Pi_f
        I = torch.eye(d, device=self._device, dtype=torch.float32)
        inv_I_2lM = torch.linalg.inv(I + 2.0 * lam * M)

        cb = CodebookState(
            c=c,
            S=c.clone(),
            N=torch.ones(C, device=self._device, dtype=torch.float32),
            Pi=Pi,
            inv_I_2lM=inv_I_2lM,
        )

        self._codebooks[key] = cb
        return key, cb

    def _save_centroid_snapshot(self) -> None:
        snapshot = {"step": self._step_count, "task_id": self._task_counter, "codebooks": {}}
        for key, cb in self._codebooks.items():
            layer_key, col_dim, row_dim, d, C, mt = key
            safe_layer = layer_key.replace(".", "_").replace("/", "_")
            tag = f"{safe_layer}_shape_{col_dim}x{row_dim}_mt{mt}"

            entry = {
                "active_centroids": cb.c.detach().cpu().clone(),
                "active_N": cb.N.detach().cpu().clone(),
                "active_S": cb.S.detach().cpu().clone(),
                "r_bar": cb.r_bar,
            }
            if cb.frozen_bank:
                entry["frozen_centroids"] = torch.cat([fs.centroids.detach().cpu() for fs in cb.frozen_bank], dim=0)
                entry["frozen_importance"] = torch.cat([fs.importance.detach().cpu() for fs in cb.frozen_bank], dim=0)
                entry["frozen_task_ids"] = [fs.task_id for fs in cb.frozen_bank for _ in range(fs.centroids.size(0))]
            snapshot["codebooks"][tag] = entry
        self._centroid_snapshots.append(snapshot)
        if self._centroid_snapshot_dir is not None:
            import os
            os.makedirs(self._centroid_snapshot_dir, exist_ok=True)
            torch.save(snapshot, os.path.join(self._centroid_snapshot_dir, f"centroids_step_{self._step_count}.pt"))

    def _compute_update(self, p: Tensor, group: dict, mt: int, layer_key: str = "", collect_metrics: bool = False):
        g = p.grad
        if g is None:
            raise RuntimeError("Found param with None grad.")
        if g.ndim not in (2, 4):
            raise ValueError(f"FOGO expects ndim 2 or 4, got {g.ndim}.")

        eps = float(group["eps"])
        G = g.view(g.size(0), -1).float() if g.ndim == 4 else g.float()
        orig_shape = g.shape
        st = self.state[p]

        if "B" not in st:
            st["B"] = torch.zeros_like(G)
        B = st["B"]
        B.mul_(float(group["momentum"])).add_(G)
        O_s = zeropower_via_newtonschulz5(B, steps=int(group["ns_steps_slow"])).float()

        if "B_fast" not in st:
            st["B_fast"] = torch.zeros_like(G)
        B_fast = st["B_fast"]
        B_fast.mul_(float(group["momentum_fast"])).add_(G)
        O_f = zeropower_via_newtonschulz5(B_fast, steps=int(group["ns_steps_fast"])).float()

        m, n = O_s.shape
        cb_key, cb = self._get_or_create_codebook(
            n,
            m,
            group,
            mt,
            layer_key=layer_key,
        )
        Pi = cb.Pi.to(torch.float32)
        d = Pi.size(1)
        C_size = cb.c.size(0)
        K_s = int(group["ns_steps_slow"])
        K_f = int(group["ns_steps_fast"])

        o_s = O_s @ Pi
        o_f = O_f @ Pi
        z = _slerp_blend(o_s, o_f, xi=float(group["xi"]), eps=eps)
        q = z / (z.norm(dim=-1, keepdim=True) + eps)

        z_tilde, r_bar_new, gamma_st_t, band_metrics = _angular_band_filter(
            z=z,
            q=q,
            c=cb.c,
            epsilon_st=float(group["epsilon_st"]),
            gamma_hi=float(group["gamma_hi"]),
            gamma_st_min=float(group["gamma_st_min"]),
            gamma_st_max=float(group["gamma_st_max"]),
            lambda_hi=float(group["lambda_hi"]),
            beta_r=float(group["beta_r"]),
            kappa=float(group["kappa"]),
            r_bar_prev=cb.r_bar,
            tau_plus=float(group["tau_plus"]),
            tau_minus=float(group["tau_minus"]),
            eps=eps,
            collect_metrics=collect_metrics,
        )
        cb.r_bar = r_bar_new

        z_bar, lt_metrics = _long_term_protect(
            z_tilde=z_tilde,
            frozen_bank=cb.frozen_bank,
            epsilon_lt=float(group["epsilon_lt"]),
            gamma_lt=float(group["gamma_lt"]),
            eps=eps,
            collect_metrics=collect_metrics,
            replay_enable=bool(group["replay_enable"]),
            replay_batch_size=int(group["replay_batch_size"]),
            replay_strength=float(group["replay_strength"]),
            replay_rho=float(group["replay_rho"]),
            replay_trigger_only=bool(group["replay_trigger_only"]),
            replay_min_cos=float(group["replay_min_cos"]),
        )

        hat_O = _unproject(
            O_s=O_s,
            o_s=o_s,
            z_bar=z_bar,
            Pi=Pi,
            inv_I_2lM=cb.inv_I_2lM,
            lam=float(group["lambda_prox"]),
        )

        metrics = None
        if collect_metrics:
            metrics = {}
            if band_metrics:
                metrics.update(band_metrics)
            if lt_metrics:
                metrics.update(lt_metrics)

            cos_zc = q @ cb.c.T
            nearest = cos_zc.max(dim=-1).values
            farthest = cos_zc.min(dim=-1).values
            pos_frac_per_row = (cos_zc > 0).float().mean(dim=-1)

            c_u = cb.c
            sample_size = min(C_size, 256)
            if C_size > 256:
                idx = torch.randperm(C_size, device=c_u.device)[:256]
                c_u = c_u[idx]
            pw = c_u @ c_u.T
            off = ~torch.eye(sample_size, dtype=torch.bool, device=c_u.device)
            c_norms = cb.c.norm(dim=-1)

            O_s_norm = O_s.norm()
            hat_O_norm = hat_O.norm()
            correction_norm = (hat_O - O_s).norm()

            o_s_hat = o_s / (o_s.norm(dim=-1, keepdim=True) + eps)
            o_f_hat = o_f / (o_f.norm(dim=-1, keepdim=True) + eps)
            z_hat = z / (z.norm(dim=-1, keepdim=True) + eps)
            cos_sf = (o_s_hat * o_f_hat).sum(dim=-1)
            xi_eff_row = (float(group["xi"]) * (1.0 + cos_sf)).clamp(0.0, 1.0)
            slerp_cos = (z_hat * o_s_hat).sum(dim=-1).clamp(-1, 1)
            slerp_angle = torch.acos(slerp_cos) * (180.0 / math.pi)
            fast_ratio = (z - o_s).norm(dim=-1) / (o_s.norm(dim=-1) + eps)
            dir_cos = torch.nn.functional.cosine_similarity(hat_O.reshape(m, -1), O_s.reshape(m, -1), dim=-1)

            metrics.update({
                "codebook/nearest_cos_mean": nearest.mean().item(),
                "codebook/nearest_cos_std": nearest.std().item(),
                "codebook/farthest_cos_mean": farthest.mean().item(),
                "codebook/cos_spread_mean": (nearest - farthest).mean().item(),
                "codebook/pos_frac_mean": pos_frac_per_row.mean().item(),
                "codebook/pairwise_cos_mean": pw[off].mean().item(),
                "codebook/pairwise_cos_max": pw[off].max().item(),
                "codebook/pairwise_cos_std": pw[off].std().item(),
                "codebook/centroid_norm_mean": c_norms.mean().item(),
                "dynamics/correction_ratio": (correction_norm / (O_s_norm + eps)).item(),
                "dynamics/hat_O_vs_O_s_ratio": (hat_O_norm / (O_s_norm + eps)).item(),
                "dynamics/hat_O_norm": hat_O_norm.item(),
                "dynamics/B_norm": B.norm().item(),
                "dynamics/B_fast_norm": B_fast.norm().item(),
                "dynamics/O_s_norm": O_s_norm.item(),
                "dynamics/dir_cos_hatO_Os_mean": dir_cos.mean().item(),
                "dynamics/dir_cos_hatO_Os_min": dir_cos.min().item(),
                "streams/cos_slow_fast_mean": cos_sf.mean().item(),
                "streams/cos_slow_fast_std": cos_sf.std().item(),
                "streams/xi_eff_mean": xi_eff_row.mean().item(),
                "streams/xi_eff_min": xi_eff_row.min().item(),
                "streams/xi_eff_max": xi_eff_row.max().item(),
                "streams/slerp_angle_deg_mean": slerp_angle.mean().item(),
                "streams/slerp_angle_deg_std": slerp_angle.std().item(),
                "streams/fast_contrib_ratio_mean": fast_ratio.mean().item(),
                "streams/o_s_norm_mean": o_s.norm(dim=-1).mean().item(),
                "streams/o_f_norm_mean": o_f.norm(dim=-1).mean().item(),
                "streams/z_norm_mean": z.norm(dim=-1).mean().item(),
                "streams/z_tilde_norm_mean": z_tilde.norm(dim=-1).mean().item(),
                "streams/z_bar_norm_mean": z_bar.norm(dim=-1).mean().item(),
                "_hist/nearest_cos": nearest.detach().cpu().float().numpy(),
                "_hist/pos_frac": pos_frac_per_row.detach().cpu().float().numpy(),
                "_hist/centroid_norm": c_norms.detach().cpu().float().numpy(),
                "_hist/dir_cos": dir_cos.detach().cpu().float().numpy(),
                "_hist/cos_slow_fast": cos_sf.detach().cpu().float().numpy(),
                "_hist/xi_eff": xi_eff_row.detach().cpu().float().numpy(),
                "_hist/slerp_angle_deg": slerp_angle.detach().cpu().float().numpy(),
                "_hist/fast_contrib_ratio": fast_ratio.detach().cpu().float().numpy(),
                "_hist/o_s_norm": o_s.norm(dim=-1).detach().cpu().float().numpy(),
                "_meta/tag": layer_key.replace(".", "_").replace("/", "_") + f"_shape_{m}x{n}_mt{mt}",
            })

            p_ = min(m, n)
            q_ = max(m, n)
            ns_flops = 2 * p_ * p_ * q_ + p_ * p_ * p_
            metrics.update({
                "flops/ns_slow": K_s * ns_flops,
                "flops/ns_fast": K_f * ns_flops,
                "flops/projection": 2 * m * n * d,
                "flops/slerp": 15 * m * d,
                "flops/kmeans": m * d * C_size,
                "flops/band_filter": 4 * m * d * C_size,
                "flops/unproject": m * d * n,
                "flops/total": ((K_s + K_f) * ns_flops + 2 * m * n * d + 15 * m * d + 5 * m * d * C_size + m * d * n),
            })

        return (hat_O.view(orig_shape) if g.ndim == 4 else hat_O), cb_key, q, metrics

    def _flush_codebook_updates(self, cb_accum: Dict[Tuple, dict], collect_metrics: bool = False) -> Tuple[Dict[str, float], Dict[str, list]]:
        scalars: Dict[str, float] = {}
        hists: Dict[str, list] = {}
        for key, acc in cb_accum.items():
            cb = self._codebooks[key]
            layer_key, col_dim, row_dim, d, C, mt = key
            safe_layer = layer_key.replace(".", "_").replace("/", "_")
            tag = f"{safe_layer}_shape_{col_dim}x{row_dim}_mt{mt}"
            eps = acc["eps"]

            eff_beta = min(acc["beta_ema"], 1.0 - 1.0 / (self._step_count + 1))
            cb.S.mul_(eff_beta).add_(acc["s_j"], alpha=(1.0 - eff_beta))
            cb.N.mul_(eff_beta).add_(acc["m_j"], alpha=(1.0 - eff_beta))

            # tilde_c = cb.S / (cb.N[:, None] + eps)
            # c_new, decor_shift = _apply_decorrelation(
            #     tilde_c, cb.c, lambda_c=acc["lambda_c"], top_r=acc["top_r"], eps=eps
            # )
            # cb.c.copy_(c_new)

            tilde_c = cb.S / (cb.N[:, None] + eps)

            c_new, decor_shift = _apply_decorrelation(
                tilde_c,
                cb.c,
                lambda_c=acc["lambda_c"],
                top_r=acc["top_r"],
                eps=eps,
            )

            c_new = torch.nan_to_num(c_new, nan=0.0, posinf=0.0, neginf=0.0)
            c_new = c_new / (c_new.norm(dim=-1, keepdim=True) + eps)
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
                        cb.c[idx[:n_pick]] = seeds
                        cb.S[idx[:n_pick]] = seeds
                        cb.N[idx[:n_pick]] = 1.0
                        if n_pick < n_dead:
                            rem = n_dead - n_pick
                            r = torch.randn(rem, d, device=self._device, dtype=cb.c.dtype)
                            r = r / (r.norm(dim=-1, keepdim=True) + 1e-8)
                            cb.c[idx[n_pick:]] = r
                            cb.S[idx[n_pick:]] = r
                            cb.N[idx[n_pick:]] = 1.0
                    else:
                        r = torch.randn(n_dead, d, device=self._device, dtype=cb.c.dtype)
                        r = r / (r.norm(dim=-1, keepdim=True) + 1e-8)
                        cb.c[idx] = r
                        cb.S[idx] = r
                        cb.N[idx] = 1.0
            cb.total_resets += n_dead

            n_frozen_total = sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            scalars.update({
                f"codebook/utilization/{tag}": u_t,
                f"codebook/u_ema/{tag}": cb.u_ema,
                f"codebook/decor_shift/{tag}": decor_shift,
                f"codebook/N_j_mean/{tag}": cb.N.mean().item(),
                f"codebook/dead_reset/{tag}": float(n_dead),
                f"codebook/r_bar/{tag}": cb.r_bar,
                f"codebook/n_frozen_total/{tag}": float(n_frozen_total),
                f"codebook/n_frozen_tasks/{tag}": float(len(cb.frozen_bank)),
            })
            hists[f"N_j/{tag}"] = cb.N.detach().cpu().float().numpy()

            if collect_metrics:
                N_mean = cb.N.mean()
                N_std = cb.N.std()
                N_sorted = cb.N.sort().values
                n_c = float(C)
                idx_arr = torch.arange(1, C + 1, device=cb.N.device, dtype=torch.float32)
                gini = (2.0 * (idx_arr * N_sorted).sum() / (n_c * N_sorted.sum() + eps) - (n_c + 1) / n_c).item()
                thr = acc["reset_threshold"]
                alive = acc["m_j"] > 0
                scalars.update({
                    f"codebook/alive_centroids/{tag}": alive.sum().item(),
                    f"codebook/dead_centroids/{tag}": (~alive).sum().item(),
                    f"codebook/N_j_min/{tag}": cb.N.min().item(),
                    f"codebook/N_j_max/{tag}": cb.N.max().item(),
                    f"codebook/N_j_std/{tag}": N_std.item(),
                    f"codebook/N_j_cv/{tag}": (N_std / (N_mean + eps)).item(),
                    f"codebook/N_j_gini/{tag}": gini,
                    f"codebook/n_dying/{tag}": ((cb.N >= thr) & (cb.N < thr * 3)).sum().item(),
                    f"codebook/n_weak/{tag}": ((cb.N >= thr * 3) & (cb.N < N_mean)).sum().item(),
                    f"codebook/n_strong/{tag}": (cb.N >= N_mean).sum().item(),
                    f"codebook/resets_this_step/{tag}": float(n_dead),
                    f"codebook/resets_total/{tag}": float(cb.total_resets),
                    f"codebook/resets_rate/{tag}": float(n_dead) / max(C, 1),
                })
        return scalars, hists

    @torch.no_grad()
    def step(self, closure=None):
        import numpy as np

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1
        do_log = (self._step_count % int(self.param_groups[0]["log_every"]) == 0)
        do_snapshot = (self._step_count % self._centroid_snapshot_every == 0)

        t_start = time.monotonic()
        if self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self._device)

        all_param_metrics: List[dict] = []
        cb_scalars: Dict[str, float] = {}
        cb_hists: Dict[str, list] = {}

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta_ema = float(group["beta_ema"])
            eps = float(group["eps"])
            upd_scale = float(group["update_scale"])

            cb_accum: Dict[Tuple, dict] = {}
            for p_pre in group["params"]:
                if p_pre.ndim not in (2, 4):
                    continue
                mt_pre = self._param_module_types.get(id(p_pre), 0)
                m_pre, n_pre = self._param_shape(p_pre)
                layer_key_pre = self._param_layer_keys.get(id(p_pre), f"param_{id(p_pre)}")

                key_pre, cb_pre = self._get_or_create_codebook(
                    n_pre,
                    m_pre,
                    group,
                    mt_pre,
                    layer_key=layer_key_pre,
                )
                if key_pre not in cb_accum:
                    C_sz, d_sz = key_pre[4], key_pre[3]
                    cb_accum[key_pre] = dict(
                        m_j=torch.zeros(C_sz, device=self._device, dtype=torch.float32),
                        s_j=torch.zeros(C_sz, d_sz, device=self._device, dtype=torch.float32),
                        z_units=[],
                        beta_ema=beta_ema,
                        eps=eps,
                        reset_threshold=float(group["reset_threshold"]),
                        reset_every=int(group["reset_every"]),
                        lambda_c=float(group["lambda_c"]),
                        top_r=int(group["top_r"]),
                    )

            for p in group["params"]:
                if p.grad is None:
                    continue
                mt = self._param_module_types.get(id(p), 0)
                layer_key = self._param_layer_keys.get(id(p), f"param_{id(p)}")
                hat_O, cb_key, q, m_dict = self._compute_update(p, group, mt, layer_key, collect_metrics=do_log)

                acc = cb_accum[cb_key]
                cb_ref = self._codebooks[cb_key]
                _kmeans_assign_stats(q, cb_ref.c, acc["m_j"], acc["s_j"])
                acc["z_units"].append(q.detach())

                p.mul_(1.0 - lr * wd)
                upd = hat_O.to(p.dtype)
                m_p, _ = self._param_shape(p)
                n_p = p.numel() // m_p
                
                # gamma_t = upd_scale * math.sqrt(float(m_p * n_p)) / upd.norm().clamp(min=1e-8)
                gamma_t = upd_scale * max(m_p, n_p) / upd.norm().clamp(min=1e-8)

                p.add_(upd, alpha=-lr * gamma_t)

                if m_dict is not None:
                    all_param_metrics.append(m_dict)

            cb_scalars, cb_hists = self._flush_codebook_updates(cb_accum, collect_metrics=do_log)

        if do_snapshot:
            self._save_centroid_snapshot()

        step_time = time.monotonic() - t_start
        self._step_times.append(step_time)
        peak_mem = torch.cuda.max_memory_allocated(self._device) if self._device.type == "cuda" else 0
        self._peak_mem_bytes.append(peak_mem)

        if not do_log:
            return None

        log: Dict = {"fogo/step": float(self._step_count)}
        if all_param_metrics:
            HIST_PREFIX = "_hist/"
            META_PREFIX = "_meta/"
            scalar_keys = [k for k in all_param_metrics[0] if not k.startswith(HIST_PREFIX) and not k.startswith(META_PREFIX)]
            hist_keys = [k for k in all_param_metrics[0] if k.startswith(HIST_PREFIX)]

            for k in scalar_keys:
                vals = [m[k] for m in all_param_metrics if k in m]
                if vals:
                    log[k] = float(np.mean(vals))

            layer_groups: Dict[str, List[dict]] = defaultdict(list)
            for m_dict in all_param_metrics:
                layer_groups[m_dict.get("_meta/tag", "unknown")].append(m_dict)

            for tag, dicts in layer_groups.items():
                for k in scalar_keys:
                    vals = [m[k] for m in dicts if k in m]
                    if vals:
                        log[f"{k}/{tag}"] = float(np.mean(vals))

            for k in hist_keys:
                arrays = [m[k] for m in all_param_metrics if k in m]
                if arrays:
                    log[k.replace(HIST_PREFIX, "hist/")] = np.concatenate(arrays)

            for tag, dicts in layer_groups.items():
                for k in hist_keys:
                    arrays = [m[k] for m in dicts if k in m]
                    if arrays:
                        log[f"hist/{tag}/{k.replace(HIST_PREFIX, '')}"] = np.concatenate(arrays)

            total_flops = sum(m.get("flops/total", 0) for m in all_param_metrics)
            if total_flops > 0:
                log["flops/total_per_step"] = total_flops
                log["flops/tflops_per_step"] = total_flops / 1e12
                log["flops/tflops_per_sec"] = total_flops / 1e12 / max(step_time, 1e-9)
                for fk in ["flops/ns_slow", "flops/ns_fast", "flops/projection", "flops/slerp", "flops/kmeans", "flops/band_filter", "flops/unproject"]:
                    vals = [m[fk] for m in all_param_metrics if fk in m]
                    if vals:
                        tf = float(sum(vals))
                        log[f"{fk}_total"] = tf
                        log[f"{fk}_pct"] = 100.0 * tf / max(total_flops, 1)

        log.update(cb_scalars)
        overall_cb: Dict[str, list] = defaultdict(list)
        for full_key, val in cb_scalars.items():
            parts = full_key.split("/")
            if len(parts) >= 3:
                overall_cb["/".join(parts[:-1])].append(val)
        for base, vals in overall_cb.items():
            log[base] = float(np.mean(vals))

        log["codebook/num_active_codebooks"] = float(len(self._codebooks))
        total_frozen = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank) for cb in self._codebooks.values())
        log["longterm/K_total_frozen"] = float(total_frozen)

        all_N_j = []
        for hist_key, arr in cb_hists.items():
            log[f"hist/{hist_key}"] = arr
            all_N_j.append(arr)
        if all_N_j:
            log["hist/N_j"] = np.concatenate(all_N_j)

        log["efficiency/step_time_ms"] = step_time * 1000.0
        log["efficiency/throughput_steps_sec"] = 1.0 / max(step_time, 1e-9)
        window = min(len(self._step_times), 100)
        recent_times = self._step_times[-window:]
        log["efficiency/avg_step_time_ms"] = float(np.mean(recent_times)) * 1000.0
        log["efficiency/p99_step_time_ms"] = float(np.percentile(recent_times, 99)) * 1000.0
        if self._device.type == "cuda":
            log["efficiency/peak_memory_MB"] = peak_mem / (1024 ** 2)
            log["efficiency/allocated_memory_MB"] = torch.cuda.memory_allocated(self._device) / (1024 ** 2)

        state_bytes = sum(
            v.numel() * v.element_size()
            for grp in self.param_groups
            for p_e in grp["params"]
            for v in self.state.get(p_e, {}).values()
            if isinstance(v, Tensor)
        )
        log["efficiency/state_memory_MB"] = state_bytes / (1024 ** 2)

        cb_mem = sum(
            sum(t.numel() * t.element_size() for t in [cb.c, cb.S, cb.N, cb.Pi]) + cb.inv_I_2lM.numel() * cb.inv_I_2lM.element_size()
            for cb in self._codebooks.values()
        )
        frozen_mem = sum(
            sum(fs.centroids.numel() * fs.centroids.element_size() + fs.importance.numel() * fs.importance.element_size() for fs in cb.frozen_bank)
            for cb in self._codebooks.values()
        )
        log["efficiency/codebook_memory_MB"] = cb_mem / (1024 ** 2)
        log["efficiency/frozen_memory_MB"] = frozen_mem / (1024 ** 2)
        log["efficiency/total_fogo_memory_MB"] = (cb_mem + frozen_mem) / (1024 ** 2)
        log["hist/step_times_ms"] = np.array([t * 1000 for t in recent_times])
        return log

    def codebook_state_dict(self) -> Dict:
        return {
            "codebooks": self._codebooks,
            "task_counter": self._task_counter,
            "centroid_snapshots": self._centroid_snapshots,
        }

    def load_codebook_state_dict(self, state: Dict) -> None:
        if "codebooks" in state:
            self._codebooks = state.get("codebooks", {})
            self._task_counter = state.get("task_counter", self._task_counter)
            self._centroid_snapshots = state.get("centroid_snapshots", [])
            return
        if "current" in state:
            self._codebooks = state.get("current", {})
            return
        self._codebooks = state

    def print_codebook_map(self) -> None:
        total_frozen = sum(sum(fs.centroids.size(0) for fs in cb.frozen_bank) for cb in self._codebooks.values())
        print(f"\n{'─'*78}")
        print(f"  FOGO v11 vision  task={self._task_counter}  active_cbs={len(self._codebooks)}  frozen_total={total_frozen}")
        print(f"{'─'*78}")
        for key, cb in sorted(self._codebooks.items(), key=lambda x: str(x[0])):
            layer_key, col_dim, row_dim, d, C, mt = key
            n_frozen = sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            
            print(
                f"  layer={layer_key:<45} "
                f"shape=({col_dim:>5},{row_dim:>6},{d:>4},{C:>4},mt{mt}) "
                f"u_ema={cb.u_ema:.3f} resets={cb.total_resets} frozen={n_frozen}"
            )
        
        print(f"{'─'*78}\n")

# ══════════════════════════════════════════════════════════════════════════════
#  Two-FOGO wrapper: FOGO_backbone + FOGO_head + AdamW_aux
# ══════════════════════════════════════════════════════════════════════════════

class FOGOWithSeparateHead:
    def __init__(
        self,
        backbone_fogo_params,
        head_fogo_params,
        adam_params,
        backbone_param_module_types=None,
        backbone_param_layer_keys=None,
        head_param_module_types=None,
        head_param_layer_keys=None,
        backbone_fogo_lr=0.02,
        head_fogo_lr=None,
        adam_lr=1e-3,
        weight_decay=0.01,
        adam_betas=(0.9, 0.95),
        adam_eps=1e-8,
        codebook_state_dict=None,
        task_id=0,
        **fogo_kwargs,
    ):
        if head_fogo_lr is None:
            head_fogo_lr = backbone_fogo_lr

        # Allow resume from new two-FOGO format.
        backbone_cb_state = None
        head_cb_state = None
        if isinstance(codebook_state_dict, dict):
            if "backbone" in codebook_state_dict or "head" in codebook_state_dict:
                backbone_cb_state = codebook_state_dict.get("backbone", None)
                head_cb_state = codebook_state_dict.get("head", None)
            else:
                # Backward compatibility: old single codebook state goes to backbone only.
                backbone_cb_state = codebook_state_dict

        backbone_kwargs = dict(fogo_kwargs)
        # Pop head-only kwargs before passing backbone_kwargs into FOGO.
        head_codebook_size = int(backbone_kwargs.pop(
            "head_codebook_size",
            min(32, int(backbone_kwargs.get("codebook_size", 64)))
        ))
        head_proj_dim = int(backbone_kwargs.pop(
            "head_proj_dim",
            min(64, int(backbone_kwargs.get("proj_dim", 96)))
        ))
        head_K_frz = int(backbone_kwargs.pop(
            "head_K_frz",
            min(8, int(backbone_kwargs.get("K_frz", 16)))
        ))
        head_gamma_lt = float(backbone_kwargs.pop(
            "head_gamma_lt",
            0.5 * float(backbone_kwargs.get("gamma_lt", 1.0))
        ))
        head_update_scale = float(backbone_kwargs.pop(
            "head_update_scale",
            0.25 * float(backbone_kwargs.get("update_scale", 0.05))
        ))
        head_replay_strength = float(backbone_kwargs.pop(
            "head_replay_strength",
            min(0.02, float(backbone_kwargs.get("replay_strength", 0.05)))
        ))

        head_kwargs = dict(backbone_kwargs)
        head_kwargs["codebook_size"] = head_codebook_size
        head_kwargs["proj_dim"] = head_proj_dim
        head_kwargs["K_frz"] = head_K_frz
        head_kwargs["gamma_lt"] = head_gamma_lt
        head_kwargs["update_scale"] = head_update_scale
        head_kwargs["replay_strength"] = head_replay_strength
        
        self._fogo_backbone = FOGO(
            params=backbone_fogo_params,
            param_module_types=backbone_param_module_types,
            param_layer_keys=backbone_param_layer_keys,
            lr=backbone_fogo_lr,
            weight_decay=weight_decay,
            codebook_state_dict=backbone_cb_state,
            task_id=task_id,
            **backbone_kwargs,
        )

        self._fogo_head = None
        if len(head_fogo_params) > 0:
            self._fogo_head = FOGO(
                params=head_fogo_params,
                param_module_types=head_param_module_types,
                param_layer_keys=head_param_layer_keys,
                lr=head_fogo_lr,
                weight_decay=weight_decay,
                codebook_state_dict=head_cb_state,
                task_id=task_id,
                **head_kwargs,
            )

        self._adam = torch.optim.AdamW(
            adam_params,
            lr=adam_lr,
            betas=adam_betas,
            eps=adam_eps,
            weight_decay=weight_decay,
        )

        self.param_groups = list(self._fogo_backbone.param_groups)
        if self._fogo_head is not None:
            self.param_groups += list(self._fogo_head.param_groups)
        self.param_groups += list(self._adam.param_groups)

    def zero_grad(self, set_to_none=True):
        self._fogo_backbone.zero_grad(set_to_none=set_to_none)
        if self._fogo_head is not None:
            self._fogo_head.zero_grad(set_to_none=set_to_none)
        self._adam.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        log_b = self._fogo_backbone.step(closure)
        log_h = self._fogo_head.step(None) if self._fogo_head is not None else None
        self._adam.step()

        if log_b is None and log_h is None:
            return None

        log = {}
        if log_b:
            log.update({f"backbone/{k}": v for k, v in log_b.items()})
        if log_h:
            log.update({f"head/{k}": v for k, v in log_h.items()})
        return log

    def set_task(self, task_id):
        print(f"[FOGO-Two] set_task({task_id})")
        self._fogo_backbone.set_task(task_id)
        if self._fogo_head is not None:
            self._fogo_head.set_task(task_id)

    def begin_task_snapshot(self):
        self._fogo_backbone.begin_task_snapshot()
        if self._fogo_head is not None:
            self._fogo_head.begin_task_snapshot()

    def freeze_task_centroids(self):
        print("[FOGO-Two] freeze backbone centroids")
        self._fogo_backbone.freeze_task_centroids()
        if self._fogo_head is not None:
            print("[FOGO-Two] freeze head centroids")
            self._fogo_head.freeze_task_centroids()

    def freeze_current_codebooks(self):
        self.freeze_task_centroids()

    def codebook_state_dict(self):
        return {
            "backbone": self._fogo_backbone.codebook_state_dict(),
            "head": self._fogo_head.codebook_state_dict() if self._fogo_head is not None else None,
        }

    def load_codebook_state_dict(self, s):
        if isinstance(s, dict) and ("backbone" in s or "head" in s):
            if s.get("backbone", None) is not None:
                self._fogo_backbone.load_codebook_state_dict(s["backbone"])
            if self._fogo_head is not None and s.get("head", None) is not None:
                self._fogo_head.load_codebook_state_dict(s["head"])
        else:
            self._fogo_backbone.load_codebook_state_dict(s)

    def print_codebook_map(self):
        print("\n[FOGO-Two] Backbone codebooks")
        self._fogo_backbone.print_codebook_map()
        if self._fogo_head is not None:
            print("\n[FOGO-Two] Head codebooks")
            self._fogo_head.print_codebook_map()

    def get_frozen_bank_summary(self):
        return {
            "backbone": self._fogo_backbone.get_frozen_bank_summary(),
            "head": self._fogo_head.get_frozen_bank_summary() if self._fogo_head is not None else {},
        }

    def state_dict(self):
        return {
            "fogo_backbone": self._fogo_backbone.state_dict(),
            "fogo_head": self._fogo_head.state_dict() if self._fogo_head is not None else None,
            "adam": self._adam.state_dict(),
        }

    def load_state_dict(self, sd):
        # New format
        if "fogo_backbone" in sd:
            self._fogo_backbone.load_state_dict(sd["fogo_backbone"])
            if self._fogo_head is not None and sd.get("fogo_head", None) is not None:
                self._fogo_head.load_state_dict(sd["fogo_head"])
            self._adam.load_state_dict(sd["adam"])
            return

        # Backward compatibility with old wrapper.
        if "fogo" in sd:
            self._fogo_backbone.load_state_dict(sd["fogo"])
            self._adam.load_state_dict(sd["adam"])
            return

        raise KeyError("Unknown optimizer state_dict format.")

class FOGOWithAuxAdam:
    def __init__(
        self,
        fogo_params,
        adam_params,
        param_module_types=None,
        param_layer_keys=None,
        fogo_lr=0.02,
        adam_lr=1e-3,
        weight_decay=0.01,
        adam_betas=(0.9, 0.95),
        adam_eps=1e-8,
        codebook_state_dict=None,
        **fogo_kwargs,
    ):
        self._fogo = FOGO(
            params=fogo_params,
            param_module_types=param_module_types,
            param_layer_keys=param_layer_keys,
            lr=fogo_lr,
            weight_decay=weight_decay,
            codebook_state_dict=codebook_state_dict,
            **fogo_kwargs,
        )
        self._adam = torch.optim.AdamW(
            adam_params,
            lr=adam_lr,
            betas=adam_betas,
            eps=adam_eps,
            weight_decay=weight_decay,
        )
        self.param_groups = self._fogo.param_groups + self._adam.param_groups

    def zero_grad(self, set_to_none=True):
        self._fogo.zero_grad(set_to_none=set_to_none)
        self._adam.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        log = self._fogo.step(closure)
        self._adam.step()
        return log

    def set_task(self, task_id): self._fogo.set_task(task_id)
    def begin_task_snapshot(self): self._fogo.begin_task_snapshot()
    def freeze_task_centroids(self): self._fogo.freeze_task_centroids()
    def freeze_current_codebooks(self): self._fogo.freeze_current_codebooks()
    def codebook_state_dict(self): return self._fogo.codebook_state_dict()
    def load_codebook_state_dict(self, s): self._fogo.load_codebook_state_dict(s)
    def print_codebook_map(self): self._fogo.print_codebook_map()
    def get_frozen_bank_summary(self): return self._fogo.get_frozen_bank_summary()

    def state_dict(self):
        return {"fogo": self._fogo.state_dict(), "adam": self._adam.state_dict()}

    def load_state_dict(self, sd):
        self._fogo.load_state_dict(sd["fogo"])
        self._adam.load_state_dict(sd["adam"])

def get_fogo_optimizer(
    model,
    model_type,
    lr=1e-3,
    weight_decay=0.01,
    codebook_state_dict=None,
    task_id=0,
    gamma_lt=0.8,
    K_frz=32,
    **fogo_kwargs,
) -> FOGOWithSeparateHead:
    _mt = model_type.upper()
    if _mt == 'RESNET18':
        backbone_p, head_p, adam_p, backbone_pmt, backbone_plk, head_pmt, head_plk = get_fogo_param_groups_resnet18(model)
    elif _mt in ('TINYVIT', 'VIT', 'TINVIT'):
        backbone_p, head_p, adam_p, backbone_pmt, backbone_plk, head_pmt, head_plk = get_fogo_param_groups_tinyvit(model)
    elif _mt == 'VGG16':
        backbone_p, head_p, adam_p, backbone_pmt, backbone_plk, head_pmt, head_plk = get_fogo_param_groups_vgg16(model)
    else:
        raise ValueError(f"get_fogo_optimizer: unknown model_type '{model_type}'")

    n_bb_tensors, n_bb_params, _ = _count_param_stats(backbone_p)
    n_head_tensors, n_head_params, _ = _count_param_stats(head_p)
    n_adam_tensors, n_adam_params, _ = _count_param_stats(adam_p)
    n_total = n_bb_params + n_head_params + n_adam_params

    print("\n" + "─" * 72)
    print("[FOGO Param Split: Two FOGOs]")
    print(f"  FOGO-backbone : {n_bb_tensors:4d} tensors | {n_bb_params:12,d} params | {100.0 * n_bb_params / max(n_total, 1):6.2f}%")
    print(f"  FOGO-head     : {n_head_tensors:4d} tensors | {n_head_params:12,d} params | {100.0 * n_head_params / max(n_total, 1):6.2f}%")
    print(f"  AdamW-aux     : {n_adam_tensors:4d} tensors | {n_adam_params:12,d} params | {100.0 * n_adam_params / max(n_total, 1):6.2f}%")
    print(f"  Total         : {n_bb_tensors + n_head_tensors + n_adam_tensors:4d} tensors | {n_total:12,d} params")
    print("─" * 72)

    # Ensure defaults are visible and passed into backbone FOGO if not already in kwargs.
    fogo_kwargs.setdefault("gamma_lt", gamma_lt)
    fogo_kwargs.setdefault("K_frz", K_frz)

    head_codebook_size = int(fogo_kwargs.get("head_codebook_size", min(32, int(fogo_kwargs.get("codebook_size", 64)))))
    head_K_frz = int(fogo_kwargs.get("head_K_frz", min(8, int(fogo_kwargs.get("K_frz", K_frz)))))

    print("[FOGO Codebook Plan]")
    print(f"  Backbone expected codebooks : {n_bb_tensors}")
    print(f"  Backbone K_frz/codebook     : {int(fogo_kwargs.get('K_frz', K_frz))}")
    print(f"  Backbone frozen/task est.   : {n_bb_tensors * int(fogo_kwargs.get('K_frz', K_frz))}")
    print(f"  Head expected codebooks     : {n_head_tensors}")
    print(f"  Head codebook_size          : {head_codebook_size}")
    print(f"  Head K_frz/codebook         : {head_K_frz}")
    print(f"  Head frozen/task est.       : {n_head_tensors * head_K_frz}")
    print("─" * 72 + "\n")

    return FOGOWithSeparateHead(
        backbone_fogo_params=backbone_p,
        head_fogo_params=head_p,
        adam_params=adam_p,
        backbone_param_module_types=backbone_pmt,
        backbone_param_layer_keys=backbone_plk,
        head_param_module_types=head_pmt,
        head_param_layer_keys=head_plk,
        backbone_fogo_lr=lr,
        head_fogo_lr=fogo_kwargs.pop("head_lr", lr),
        adam_lr=fogo_kwargs.pop("adam_lr", lr),
        weight_decay=weight_decay,
        codebook_state_dict=codebook_state_dict,
        task_id=task_id,
        **fogo_kwargs,
    )

# def get_fogo_optimizer(
#     model,
#     model_type,
#     lr=1e-3,
#     weight_decay=0.01,
#     codebook_state_dict=None,
#     task_id=0,
#     gamma_lt=0.8,
#     K_frz=32,
#     **fogo_kwargs,
# ) -> FOGOWithAuxAdam:
#     _mt = model_type.upper()
#     if _mt == 'RESNET18':
#         fogo_p, adam_p, pmt, plk = get_fogo_param_groups_resnet18(model)
#     elif _mt in ('TINYVIT', 'VIT', 'TINVIT'):
#         fogo_p, adam_p, pmt, plk = get_fogo_param_groups_tinyvit(model)
#     elif _mt == 'VGG16':
#         fogo_p, adam_p, pmt, plk = get_fogo_param_groups_vgg16(model)
#     else:
#         raise ValueError(f"get_fogo_optimizer: unknown model_type '{model_type}'")

#     n_fogo_tensors, n_fogo_params, n_fogo_trainable = _count_param_stats(fogo_p)
#     n_adam_tensors, n_adam_params, n_adam_trainable = _count_param_stats(adam_p)
#     n_total = n_fogo_params + n_adam_params

#     print("\n" + "─" * 72)
#     print("[FOGO Param Split]")
#     print(f"  FOGO-managed : {n_fogo_tensors:4d} tensors | {n_fogo_params:12,d} params | {100.0 * n_fogo_params / max(n_total, 1):6.2f}%")
#     print(f"  AdamW-managed: {n_adam_tensors:4d} tensors | {n_adam_params:12,d} params | {100.0 * n_adam_params / max(n_total, 1):6.2f}%")
#     print(f"  Total        : {n_fogo_tensors + n_adam_tensors:4d} tensors | {n_total:12,d} params")
#     print("─" * 72 + "\n")

#     expected_codebooks = n_fogo_tensors
#     print("[FOGO Codebook Plan]")
#     print(f"  Expected layer-wise codebooks: {expected_codebooks}")
#     print(f"  K_frz per codebook          : {K_frz}")
#     print(f"  Frozen per task estimate    : {expected_codebooks * K_frz}")
#     print("─" * 72 + "\n")

#     return FOGOWithAuxAdam(
#         fogo_params=fogo_p,
#         adam_params=adam_p,
#         param_module_types=pmt,
#         param_layer_keys=plk,
#         fogo_lr=lr,
#         adam_lr=lr / 10,
#         weight_decay=weight_decay,
#         codebook_state_dict=codebook_state_dict,
#         task_id=task_id,
#         gamma_lt=gamma_lt,
#         K_frz=K_frz,
#         **fogo_kwargs,
#     )