"""
rp_ogd.py — RP-OGD: memory-matched projected-gradient baseline.

Shares FOGO's memory substrate exactly (same Rademacher projection, same
projected dimension d, same stage organisation, same proximal lifting, same
Muon-style base update), but replaces representative codebook construction
and adaptive short-/long-term correction with:

  * plain storage: during each task, projected update directions are pushed
    into a per-stage staging buffer; at each task boundary, up to
    `dirs_per_task_per_stage` of them are Gram-Schmidt-appended to a frozen
    orthonormal basis (OGD semantics: protect previous tasks);
  * hard projection: on subsequent tasks the projected update is orthogonally
    projected against ALL frozen directions, regardless of sign:
        z_bar = Z - (Z B^T) B      for orthonormal frozen basis B.

Memory matching: with dirs_per_task_per_stage equal to FOGO's per-stage
freeze quota and the same d, RP-OGD stores the same number of projected
directions under the same persistent-memory budget.
"""

import torch
from typing import Dict, List

from interventions.projected_memory_common import (
    ProjectedMemoryMuonBase, gram_schmidt_append)


class RPOGD(ProjectedMemoryMuonBase):

    def __init__(self, model, lr=2e-3, adam_lr=None, momentum=0.95,
                 ns_steps=5, proj_dim=256, lambda_prox=1.0, seed=1234,
                 dirs_per_task_per_stage=20, max_dirs_per_stage=200,
                 store_every=10, rows_per_store=2):
        super().__init__(model, lr=lr, adam_lr=adam_lr, momentum=momentum,
                         ns_steps=ns_steps, proj_dim=proj_dim,
                         lambda_prox=lambda_prox, seed=seed)
        self.dirs_per_task = int(dirs_per_task_per_stage)
        self.max_dirs = int(max_dirs_per_stage)
        self.store_every = int(store_every)
        self.rows_per_store = int(rows_per_store)

        d = self.proj_dim
        self._frozen: Dict[str, torch.Tensor] = {}     # stage -> (k, d) orthonormal
        self._staging: Dict[str, List[torch.Tensor]] = {}
        self._d = d

    # ── correction: hard orthogonal projection against frozen basis ─────────
    def _correct(self, stage: str, Z: torch.Tensor) -> torch.Tensor:
        # store raw (pre-correction) directions from the current task
        if self._step_count % self.store_every == 0:
            norms = Z.norm(dim=1)
            k = min(self.rows_per_store, Z.size(0))
            idx = torch.topk(norms, k).indices
            buf = self._staging.setdefault(stage, [])
            for i in idx:
                v = Z[i]
                n = v.norm()
                if n > 1e-8:
                    buf.append((v / n).detach().clone())
            # FIFO cap on the staging buffer
            cap = 4 * self.dirs_per_task
            if len(buf) > cap:
                del buf[: len(buf) - cap]

        B = self._frozen.get(stage)
        if B is None or B.numel() == 0:
            return Z
        z_bar = Z - (Z @ B.T) @ B
        return z_bar

    # ── task boundary: freeze most recent staged directions ─────────────────
    def end_task(self, model, loader, device, criterion, task_id: int):
        for stage, buf in self._staging.items():
            if not buf:
                continue
            cur = self._frozen.get(
                stage, torch.zeros(0, self._d, device=self._device))
            take = torch.stack(buf[-self.dirs_per_task:], dim=0)
            cur = gram_schmidt_append(cur, take, max_total=self.max_dirs)
            self._frozen[stage] = cur
        self._staging = {}
        n = {s: int(b.size(0)) for s, b in self._frozen.items()}
        print(f"[RP-OGD] task {task_id} frozen dirs/stage: {n}  "
              f"({self.memory_bytes()/1e6:.2f} MB)")

    def memory_bytes(self) -> int:
        return sum(int(b.numel()) * 4 for b in self._frozen.values())
