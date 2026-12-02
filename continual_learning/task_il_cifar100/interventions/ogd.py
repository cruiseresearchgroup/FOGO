"""
ogd.py — Orthogonal Gradient Descent (Farajtabar et al., AISTATS 2020).

Full-parameter-space gradient basis:
  * at each task boundary, loss gradients from `n_dirs_per_task` mini-batches
    are flattened over all trainable parameters, Gram-Schmidt orthonormalized
    against the existing basis, and stored (dtype configurable; fp16 default
    to keep the basis on-GPU);
  * during subsequent tasks, every gradient is projected onto the orthogonal
    complement of the stored basis before an inner SGD(+momentum) step, as in
    the original method:   g <- g - sum_j <g, v_j> v_j.

The basis is O(n_dirs * |theta|); this large memory footprint is intentional,
as OGD is the full-space reference for FOGO's compact projected memory.
"""

import torch
from typing import List


class OGD(torch.optim.Optimizer):

    def __init__(self, model, lr=0.01, momentum=0.0, weight_decay=0.0,
                 n_dirs_per_task=10, max_dirs=200,
                 storage_dtype="float16", chunk=8):
        params = [p for p in model.parameters() if p.requires_grad]
        super().__init__([dict(params=params, lr=lr, momentum=momentum,
                               weight_decay=weight_decay)], defaults={})
        self._params: List[torch.nn.Parameter] = params
        self._numels = [p.numel() for p in params]
        self._D = sum(self._numels)
        self._device = params[0].device
        self.n_dirs_per_task = int(n_dirs_per_task)
        self.max_dirs = int(max_dirs)
        self.chunk = int(chunk)
        self._dtype = getattr(torch, storage_dtype)
        self.basis = torch.zeros(0, self._D, device=self._device,
                                 dtype=self._dtype)

    # ── flatten / unflatten ──────────────────────────────────────────────────
    def _flat_grad(self) -> torch.Tensor:
        chunks = []
        for p in self._params:
            if p.grad is None:
                chunks.append(torch.zeros(p.numel(), device=self._device))
            else:
                chunks.append(p.grad.detach().reshape(-1).float())
        return torch.cat(chunks)

    def _write_grad(self, g: torch.Tensor):
        off = 0
        for p, n in zip(self._params, self._numels):
            if p.grad is not None:
                p.grad.copy_(g[off:off + n].view_as(p.grad))
            off += n

    def _project_out(self, g: torch.Tensor) -> torch.Tensor:
        B = self.basis
        for i in range(0, B.size(0), self.chunk):
            blk = B[i:i + self.chunk].float()      # (c, D)
            g -= blk.T @ (blk @ g)
        return g

    # ── training step: project gradient, inner SGD ───────────────────────────
    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        group = self.param_groups[0]
        lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]

        if self.basis.size(0) > 0:
            g = self._flat_grad()
            g = self._project_out(g)
            self._write_grad(g)

        for p in self._params:
            if p.grad is None:
                continue
            d = p.grad
            if wd != 0:
                d = d.add(p, alpha=wd)
            if mom != 0:
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(d)
                buf = st["momentum_buffer"]
                buf.mul_(mom).add_(d)
                d = buf
            p.add_(d, alpha=-lr)
        return None

    # ── task lifecycle ───────────────────────────────────────────────────────
    def begin_task(self, task_id: int):
        for p in self._params:      # fresh inner state each task, like baselines
            self.state[p] = {}

    @torch.no_grad()
    def end_task(self, model, loader, device, criterion, task_id: int):
        was_training = model.training
        model.eval()                # stable BN statistics for stored gradients
        stored = 0
        it = iter(loader)
        while stored < self.n_dirs_per_task and self.basis.size(0) < self.max_dirs:
            try:
                inputs, labels, _, _ = next(it)
            except StopIteration:
                break
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.enable_grad():
                for p in self._params:
                    p.grad = None
                loss = criterion(model(inputs), labels)
                loss.backward()
            v = self._flat_grad()
            for _ in range(2):      # two-pass Gram-Schmidt
                v = self._project_out(v)
            n = v.norm()
            if n > 1e-8:
                self.basis = torch.cat(
                    [self.basis, (v / n).to(self._dtype).unsqueeze(0)], dim=0)
                stored += 1
        for p in self._params:
            p.grad = None
        if was_training:
            model.train()
        print(f"[OGD] task {task_id}: basis {self.basis.size(0)} dirs "
              f"({self.memory_bytes()/1e6:.1f} MB)")

    def memory_bytes(self) -> int:
        return int(self.basis.numel()) * self.basis.element_size()
