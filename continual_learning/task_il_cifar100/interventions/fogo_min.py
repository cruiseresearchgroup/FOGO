"""
fogo_min.py — FOGO-Min: the minimal FOGO variant.

Keeps only orthogonalization + projected directional memory:

  * a single momentum stream B_t = mu*B_{t-1} + G_t, Newton-Schulz
    orthogonalized as in Muon (no fast stream, no SLERP fusion);
  * the same Rademacher projection into R^d (FOGO substrate);
  * ONE online codebook per stage of representative projected directions,
    updated by EMA nearest-centroid assignment (no decorrelation, no
    re-seeding, no frozen long-term bank; the codebook persists across
    tasks);
  * one fixed correction rule: projected components that conflict with
    stored centroids (<q, c_bar> < 0) are removed with unit coefficient
    (no angular safe band, no over-alignment deflation, no adaptive
    scheduling):
        z_bar_i = z_i - sum_{j: <q_i, c_j> < 0} <z_i, c_j> c_j
  * the same proximal lifting back to parameter space.

Hyperparameters beyond capacity (d, C): standard momentum/EMA constants
only (mu, beta_ema, lambda_prox).
"""

import torch
from typing import Dict

from interventions.projected_memory_common import ProjectedMemoryMuonBase


class _StageCodebook:
    def __init__(self, C: int, d: int, device, seed: int):
        self.C, self.d = C, d
        self.c = torch.zeros(C, d, device=device)       # unit centroids
        self.S = torch.zeros(C, d, device=device)       # EMA direction sums
        self.N = torch.zeros(C, device=device)          # EMA counts
        self.initialized = False
        self._gen = torch.Generator(device="cpu").manual_seed(seed)
        # per-step accumulators
        self.m_acc = torch.zeros(C, device=device)
        self.s_acc = torch.zeros(C, d, device=device)

    def maybe_init(self, q: torch.Tensor):
        if self.initialized:
            return
        m = q.size(0)
        idx = torch.randperm(m, generator=self._gen)[: self.C]
        take = q[idx.to(q.device)]
        k = take.size(0)
        self.c[:k] = take
        if k < self.C:  # pad with random unit vectors
            r = torch.randn(self.C - k, self.d, generator=self._gen)
            self.c[k:] = (r / (r.norm(dim=1, keepdim=True) + 1e-8)).to(q.device)
        self.initialized = True


class FOGOMin(ProjectedMemoryMuonBase):

    def __init__(self, model, lr=2e-3, adam_lr=None, momentum=0.97,
                 ns_steps=5, proj_dim=256, codebook_size=96,
                 beta_ema=0.96, lambda_prox=1.0, seed=1234):
        super().__init__(model, lr=lr, adam_lr=adam_lr, momentum=momentum,
                         ns_steps=ns_steps, proj_dim=proj_dim,
                         lambda_prox=lambda_prox, seed=seed)
        self.C = int(codebook_size)
        self.beta_ema = float(beta_ema)
        self._cb_seed = int(seed)
        self._codebooks: Dict[str, _StageCodebook] = {}

    def _cb(self, stage: str) -> _StageCodebook:
        if stage not in self._codebooks:
            self._codebooks[stage] = _StageCodebook(
                self.C, self.proj_dim, self._device,
                seed=self._cb_seed + abs(hash(stage)) % 100003)
        return self._codebooks[stage]

    # ── correction: unit-coefficient removal of conflicting components ──────
    def _correct(self, stage: str, Z: torch.Tensor) -> torch.Tensor:
        cb = self._cb(stage)
        eps = 1e-8
        q = Z / (Z.norm(dim=1, keepdim=True) + eps)     # (m, d)
        cb.maybe_init(q.detach())

        sims = q @ cb.c.T                               # (m, C)
        coeff = Z @ cb.c.T                              # <z_i, c_j>
        neg = (sims < 0).float()
        z_bar = Z - (coeff * neg) @ cb.c

        # accumulate EMA sufficient statistics (flushed once per step)
        assign = sims.argmax(dim=1)                     # (m,)
        cb.m_acc.scatter_add_(0, assign,
                              torch.ones_like(assign, dtype=cb.m_acc.dtype))
        cb.s_acc.scatter_add_(0, assign.unsqueeze(1).expand(-1, self.proj_dim),
                              q.detach())
        return z_bar

    def _post_step(self):
        b, eps = self.beta_ema, 1e-8
        for cb in self._codebooks.values():
            if cb.m_acc.sum() == 0:
                continue
            cb.S.mul_(b).add_(cb.s_acc, alpha=1 - b)
            cb.N.mul_(b).add_(cb.m_acc, alpha=1 - b)
            active = cb.N > eps
            new_c = cb.S[active] / (cb.N[active].unsqueeze(1) + eps)
            cb.c[active] = new_c / (new_c.norm(dim=1, keepdim=True) + eps)
            cb.m_acc.zero_()
            cb.s_acc.zero_()

    # codebook persists across tasks; only inner momentum/Adam state resets
    def end_task(self, model, loader, device, criterion, task_id: int):
        print(f"[FOGO-Min] task {task_id} done  "
              f"(codebooks: {len(self._codebooks)} stages x C={self.C}, "
              f"{self.memory_bytes()/1e6:.2f} MB)")

    def memory_bytes(self) -> int:
        return sum(int(cb.c.numel()) * 4 for cb in self._codebooks.values())
