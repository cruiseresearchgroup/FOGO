"""
projected_memory_common.py — shared substrate for RP-OGD and FOGO-Min.

Both baselines share FOGO's exact memory substrate:
  * the same Rademacher projection (imported from interventions.fogo, entries
    ±1/sqrt(d), seeded per (stage, row_dim, d)),
  * the same proximal lifting  O_hat = O + 2*lam * (z_bar - z) @ inv(I+2*lam*M) @ Pi^T
    with M = Pi^T Pi,
  * the same Muon-style base update (momentum + Newton-Schulz) on backbone
    conv weights, with an auxiliary Adam for all remaining parameters — the
    same split used by the repo's Muon baseline for RESNET18.

Directions live in the stage-shared d-dimensional space (one memory per
stage: backbone.stem, backbone.layer1..4), with shape-specific projections,
mirroring FOGO's stage organisation.
"""

import torch
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from interventions.fogo import make_rademacher_projection
from interventions.muon import zeropower_via_newtonschulz5


# ── stage mapping (mirrors fogo._resnet18_stage_key) ─────────────────────────

def resnet18_stage_key(name: str) -> str:
    if name.startswith("stem"):
        return "backbone.stem"
    for i in range(1, 5):
        if name.startswith(f"layer{i}"):
            return f"backbone.layer{i}"
    return "backbone.other"


# ── projection state ─────────────────────────────────────────────────────────

@dataclass
class ProjState:
    Pi: torch.Tensor           # (row_dim, d), entries ±1/sqrt(d)
    inv_I_2lM: torch.Tensor    # (d, d)
    row_dim: int
    d: int


def build_projection(row_dim: int, d: int, lam: float, seed: int,
                     device) -> ProjState:
    Pi = make_rademacher_projection(int(row_dim), int(d), int(seed),
                                    device, torch.float32)
    M = Pi.T @ Pi
    I = torch.eye(d, device=device, dtype=torch.float32)
    inv_I_2lM = torch.linalg.inv(I + 2.0 * lam * M)
    return ProjState(Pi=Pi, inv_I_2lM=inv_I_2lM, row_dim=int(row_dim), d=int(d))


def prox_lift(O: torch.Tensor, z_bar: torch.Tensor, z: torch.Tensor,
              ps: ProjState, lam: float) -> torch.Tensor:
    """FOGO's proximal lifting: O + Pi u,  u = (I+2*lam*M)^{-1} (2*lam*(z_bar - z))."""
    delta = z_bar - z
    u = (2.0 * lam) * (delta @ ps.inv_I_2lM)
    return O + u @ ps.Pi.T


# ── param split (matches the repo's Muon hybrid for RESNET18) ────────────────

def muon_backbone_split(model) -> Tuple[List[Tuple[str, torch.nn.Parameter]],
                                        List[torch.nn.Parameter]]:
    """Backbone 4D conv weights -> memory pipeline; everything else -> aux Adam."""
    mem_named = [(n, p) for n, p in model.backbone.named_parameters()
                 if p.ndim == 4 and p.requires_grad]
    aux = ([p for p in model.backbone.parameters()
            if p.ndim < 4 and p.requires_grad]
           + [p for p in model.head.parameters() if p.requires_grad])
    return mem_named, aux


# ── base optimizer: Muon on the memory group + aux Adam ──────────────────────

class ProjectedMemoryMuonBase(torch.optim.Optimizer):
    """
    Group 0 (use_mem=True):  backbone conv weights.  Muon-style update
        (SGD-momentum + Newton-Schulz), then a subclass-defined projected-space
        correction, then FOGO's proximal lifting, then Muon's shape scaling.
    Group 1 (use_mem=False): aux Adam (betas (0.9, 0.95)), as in the repo's
        Muon hybrid.
    Inner state (momentum / Adam moments) is reset at every task boundary so
    that persistent optimizers match the per-task-fresh baselines.
    """

    def __init__(self, model, lr=2e-3, adam_lr=None, momentum=0.95,
                 ns_steps=5, proj_dim=256, lambda_prox=1.0, seed=1234,
                 stage_key_fn=resnet18_stage_key):
        mem_named, aux_params = muon_backbone_split(model)
        mem_params = [p for _, p in mem_named]
        groups = [
            dict(params=mem_params, use_mem=True, lr=lr,
                 momentum=momentum, ns_steps=ns_steps),
            dict(params=aux_params, use_mem=False, lr=(adam_lr or lr),
                 betas=(0.9, 0.95), eps=1e-10),
        ]
        super().__init__(groups, defaults={})

        self.proj_dim = int(proj_dim)
        self.lambda_prox = float(lambda_prox)
        self.projection_seed = int(seed)
        self._device = mem_params[0].device if mem_params else torch.device("cpu")
        self._task_id = 0
        self._step_count = 0

        # param -> (stage_key, row_dim)
        self._meta: Dict[torch.nn.Parameter, Tuple[str, int]] = {}
        for name, p in mem_named:
            m = p.shape[0]
            n = p.numel() // m
            self._meta[p] = (stage_key_fn(name), int(n))

        self._projections: Dict[Tuple[str, int], ProjState] = {}

    # -- projections --
    def _proj(self, stage: str, row_dim: int) -> ProjState:
        key = (stage, row_dim)
        if key not in self._projections:
            seed = (self.projection_seed
                    + 1000003 * int(row_dim) + 1009 * self.proj_dim
                    + abs(hash(stage)) % 999983)
            self._projections[key] = build_projection(
                row_dim, self.proj_dim, self.lambda_prox, seed, self._device)
        return self._projections[key]

    # -- task lifecycle --
    def begin_task(self, task_id: int):
        self._task_id = int(task_id)
        # reset inner state for parity with per-task-fresh baseline optimizers
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p] = {}

    def end_task(self, model, loader, device, criterion, task_id: int):
        pass  # subclasses override if they consolidate at boundaries

    def memory_bytes(self) -> int:
        return 0

    # -- subclass hook: correct Z (m, d) in projected space; return z_bar --
    def _correct(self, stage: str, Z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    # called once per step after all params processed (for stat flushes)
    def _post_step(self):
        pass

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        self._step_count += 1

        for group in self.param_groups:
            if group["use_mem"]:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p.grad)
                    buf = state["momentum_buffer"]
                    beta = group["momentum"]
                    buf.lerp_(p.grad, 1 - beta)
                    update = p.grad.lerp(buf, beta)          # nesterov mix
                    m = p.shape[0]
                    U2 = update.view(m, -1)
                    O = zeropower_via_newtonschulz5(
                        U2, steps=group["ns_steps"]).float()

                    stage, row_dim = self._meta[p]
                    ps = self._proj(stage, row_dim)
                    Z = O @ ps.Pi                            # (m, d)
                    z_bar = self._correct(stage, Z)
                    if z_bar is not Z:
                        O = prox_lift(O, z_bar, Z, ps, self.lambda_prox)

                    O = O * max(1, U2.size(0) / U2.size(1)) ** 0.5
                    p.add_(O.view_as(p), alpha=-group["lr"])
            else:
                # aux Adam (matches muon.py's adam_update)
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p.grad)
                        state["exp_avg_sq"] = torch.zeros_like(p.grad)
                        state["adam_step"] = 0
                    state["adam_step"] += 1
                    t = state["adam_step"]
                    b1, b2 = group["betas"]
                    ea, eas = state["exp_avg"], state["exp_avg_sq"]
                    ea.lerp_(p.grad, 1 - b1)
                    eas.lerp_(p.grad.square(), 1 - b2)
                    ea_hat = ea / (1 - b1 ** t)
                    eas_hat = eas / (1 - b2 ** t)
                    p.add_(ea_hat / (eas_hat.sqrt() + group["eps"]),
                           alpha=-group["lr"])

        self._post_step()
        return None


# ── small numerics helpers ───────────────────────────────────────────────────

def gram_schmidt_append(basis: torch.Tensor, vecs: torch.Tensor,
                        max_total: int, eps: float = 1e-6) -> torch.Tensor:
    """Append rows of `vecs` (k, d) to orthonormal `basis` (b, d), re-orthonormalising
    (two passes) and skipping near-dependent vectors. Returns new basis."""
    cur = basis
    for v in vecs:
        v = v.clone().float()
        # two-pass projection for numerical stability
        for _ in range(2):
            if cur.numel():
                coeff = cur @ v            # (b,)
                v = v - coeff @ cur        # (d,)
        n = v.norm()
        if n > eps:
            v = (v / n).unsqueeze(0)
            cur = torch.cat([cur, v], dim=0) if cur.numel() else v
            if cur.size(0) >= max_total:
                break
    return cur
