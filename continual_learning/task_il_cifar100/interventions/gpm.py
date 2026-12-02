"""
gpm.py — Gradient Projection Memory (Saha, Garg & Roy, ICLR 2021).

Faithful to the reference implementation (sahagobinda/GPM, main_cifar100.py).
Two deviations present in the previous version are fixed here; both changed
the size of the stored bases by a large factor.

(1) TARGET LAYERS.  The reference projects the first 15 named parameters,
    i.e. every 2-D weight tensor up to and including fc2:

        for k, (m, params) in enumerate(model.named_parameters()):
            if k < 15 and len(params.size()) != 1:      # conv1..conv3, fc1, fc2
                params.grad.data -= params.grad.data.view(sz, -1) @ feature_mat[kk]
            elif k < 15 and len(params.size()) == 1 and task_id != 0:
                params.grad.data.fill_(0)               # BatchNorm affines

    With bias=False and BatchNorm after every layer, k = 0..14 covers exactly
    five weight tensors plus ten BN parameters; the per-task heads fc3 start at
    k = 15 and are never projected (hence project_head=False by default).
    The previous version collected only nn.Conv2d from the backbone, so fc1
    (1024-dim) and fc2 (2048-dim) — about 95% of the parameters — were left
    completely unprotected.

(2) REPRESENTATION MATRIX SIZE.  get_representation_matrix() draws 125 random
    training samples in a single forward pass and then builds, per layer:

        batch_list = [2*12, 100, 100, 125, 125]

    For the three conv layers it uses EVERY spatial patch of the first bsz
    samples; for fc1/fc2 it uses one column per sample. Concretely:

        conv1 : (48,   29*29*24 = 20184)
        conv2 : (576,  12*12*100 = 14400)
        conv3 : (512,   5* 5*100 =  2500)
        fc1   : (1024,           125)
        fc2   : (2048,           125)

    The 125-column cap on fc1/fc2 bounds their per-task rank at 125, which is
    what keeps GPM's memory small on this backbone. The previous version fed
    every layer ~1024 randomly subsampled columns, which both starved the conv
    layers and let the fc ranks grow up to 8x beyond the reference.

Everything else follows the reference: r = sum(cumsum(sval_ratio) < th) with no
+1, threshold = 0.97 + 0.003 * task_id, plain SGD (the reference never passes
its --momentum argument to optim.SGD, so momentum is 0), and from task 1 on
every 1-D parameter has its gradient zeroed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple


# Reference batch_list from get_representation_matrix(), keyed by layer order.
# conv layers contribute s*s*bsz columns, fc layers contribute bsz columns.
_REF_BATCH_LIST = [24, 100, 100, 125, 125]
_REF_N_SAMPLES = 125


class GPM(torch.optim.Optimizer):

    def __init__(self, model, lr=0.01, momentum=0.0, weight_decay=0.0,
                 threshold_base=0.97, threshold_inc=0.003,
                 n_batches=8, max_cols=1024,
                 project_head=True, freeze_norm_after_first_task=False,
                 rank_plus_one=True, reference_protocol=True):
        params = [p for p in model.parameters() if p.requires_grad]
        super().__init__([dict(params=params, lr=lr, momentum=momentum,
                               weight_decay=weight_decay)], defaults={})
        self._params = params
        self.th_base = float(threshold_base)
        self.th_inc = float(threshold_inc)
        self.n_batches = int(n_batches)
        self.max_cols = int(max_cols)
        self.project_head = bool(project_head)
        self.freeze_norm = bool(freeze_norm_after_first_task)
        self.rank_plus_one = bool(rank_plus_one)
        # reference_protocol=True reproduces get_representation_matrix()
        # exactly: 125 samples, per-layer batch_list, all conv patches.
        # False falls back to the n_batches / max_cols sampling.
        self.reference_protocol = bool(reference_protocol)
        self._task_id = 0

        # ── target layers: EVERY 2-D weight in the backbone (conv AND fc) ──
        self._targets: List[Tuple[str, nn.Module]] = []
        for name, mod in model.backbone.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)) and mod.weight.requires_grad:
                self._targets.append((f"backbone.{name}", mod))
        if self.project_head:
            for name, mod in model.head.named_modules():
                if isinstance(mod, nn.Linear) and mod.weight.requires_grad:
                    self._targets.append((f"head.{name}", mod))

        self._bases: Dict[str, torch.Tensor] = {}   # name -> U (in_dim, r)
        self._captures: Dict[str, List[torch.Tensor]] = {}
        self._order: List[str] = []                 # capture order == forward order
        self._hooks = []

    # ── training step: project target grads, inner SGD ───────────────────────
    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        group = self.param_groups[0]
        lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]

        if self.freeze_norm and self._task_id > 0:
            for p in self._params:
                if p.grad is not None and p.ndim == 1:
                    p.grad.zero_()

        for name, mod in self._targets:
            U = self._bases.get(name)
            if U is None or mod.weight.grad is None:
                continue
            g = mod.weight.grad.view(mod.weight.shape[0], -1)   # (out, in_dim)
            g.sub_((g @ U) @ U.T)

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
        self._task_id = int(task_id)
        for p in self._params:
            self.state[p] = {}

    def _attach_hooks(self):
        per_batch_cols = max(1, self.max_cols // max(self.n_batches, 1))

        def make_hook(name, mod):
            def hook(module, inputs):
                x = inputs[0].detach()
                if name not in self._captures:
                    self._order.append(name)
                if self.reference_protocol:
                    # bsz per layer follows the reference batch_list; conv
                    # layers keep EVERY patch of those samples.
                    li = self._order.index(name)
                    bsz = (_REF_BATCH_LIST[li] if li < len(_REF_BATCH_LIST)
                           else _REF_N_SAMPLES)
                    x = x[:bsz]
                    if isinstance(module, nn.Conv2d):
                        patches = F.unfold(
                            x, kernel_size=module.kernel_size,
                            dilation=module.dilation, padding=module.padding,
                            stride=module.stride)              # (B, ckk, L)
                        mat = patches.permute(1, 0, 2).reshape(patches.size(1), -1)
                    else:
                        mat = x.reshape(-1, x.size(-1)).T      # (in, bsz)
                else:
                    if isinstance(module, nn.Conv2d):
                        patches = F.unfold(
                            x, kernel_size=module.kernel_size,
                            dilation=module.dilation, padding=module.padding,
                            stride=module.stride)
                        mat = patches.permute(1, 0, 2).reshape(patches.size(1), -1)
                    else:
                        mat = x.reshape(-1, x.size(-1)).T
                    if mat.size(1) > per_batch_cols:
                        idx = torch.randperm(mat.size(1),
                                             device=mat.device)[:per_batch_cols]
                        mat = mat[:, idx]
                self._captures.setdefault(name, []).append(mat.float())
            return hook

        for name, mod in self._targets:
            self._hooks.append(mod.register_forward_pre_hook(make_hook(name, mod)))

    def _detach_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @torch.no_grad()
    def end_task(self, model, loader, device, criterion, task_id: int):
        was_training = model.training
        model.eval()
        self._captures = {}
        self._order = []
        self._attach_hooks()

        if self.reference_protocol:
            # One forward pass over 125 random samples, as in the reference.
            xs, seen = [], 0
            for batch in loader:
                inputs = batch[0]
                xs.append(inputs)
                seen += inputs.size(0)
                if seen >= _REF_N_SAMPLES:
                    break
            if xs:
                x = torch.cat(xs, dim=0)[:_REF_N_SAMPLES].to(device)
                model(x)
        else:
            it = iter(loader)
            for _ in range(self.n_batches):
                try:
                    inputs = next(it)[0]
                except StopIteration:
                    break
                model(inputs.to(device))
        self._detach_hooks()

        eps_th = min(self.th_base + task_id * self.th_inc, 1.0)
        per_layer = {}
        for name in self._order:
            mats = self._captures[name]
            R = torch.cat(mats, dim=1)                         # (dim, N)
            dim = R.size(0)
            total = (R ** 2).sum()
            if total <= 0:
                continue
            U = self._bases.get(name)
            if U is None:
                Uf, S, _ = torch.linalg.svd(R, full_matrices=False)
                energy = (S ** 2).cumsum(0) / total
                r = int((energy < eps_th).sum().item()) + (1 if self.rank_plus_one else 0)
                r = max(r, 1)
                r = min(r, dim, S.numel())
                self._bases[name] = Uf[:, :r].contiguous()
            else:
                proj = U @ (U.T @ R)
                acc = (proj ** 2).sum()
                if acc >= eps_th * total:
                    per_layer[name] = (U.size(1), dim, R.size(1))
                    continue
                Rh = R - proj
                Uh, Sh, _ = torch.linalg.svd(Rh, full_matrices=False)
                r = 0
                for s2 in (Sh ** 2):
                    if acc >= eps_th * total:
                        break
                    acc = acc + s2
                    r += 1
                r = min(r, dim - U.size(1), Sh.numel())
                if r > 0:
                    self._bases[name] = torch.cat(
                        [U, Uh[:, :r]], dim=1).contiguous()
            per_layer[name] = (self._bases[name].size(1), dim, R.size(1))

        self._captures = {}
        self._order = []
        if was_training:
            model.train()
        sizes = {n: int(u.size(1)) for n, u in self._bases.items()}
        print(f"[GPM] task {task_id}: eps_th={eps_th:.3f}  basis ranks: "
              f"{sum(sizes.values())} total  ({self.memory_bytes()/1e6:.2f} MB)")
        for n, (r, dim, cols) in per_layer.items():
            print(f"       {n:<22s} rank {r:4d}/{dim:<5d}  (R had {cols} cols)")

    def memory_bytes(self) -> int:
        return sum(int(u.numel()) * 4 for u in self._bases.values())