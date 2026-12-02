"""
upgd.py — Utility-based Perturbed Gradient Descent

Reference: https://github.com/mohmdelsayed/upgd
Paper: "Loss of Plasticity in Deep Continual Learning" (Elsayed & Mahmood, 2024)

Modified: removed original 2x lr multiplier so that lr=2e-3 here
is comparable to lr=2e-3 in Adam.

Provides:
  UPGD                          — standalone, all params
  SingleDeviceUPGDWithAuxAdam   — UPGD for backbone + AdamW for head/aux
"""

import torch


def adam_update(grad, buf1, buf2, step, betas, eps):
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0] ** step)
    buf2c = buf2 / (1 - betas[1] ** step)
    return buf1c / (buf2c.sqrt() + eps)


class UPGD(torch.optim.Optimizer):
    """
    Utility-based Perturbed Gradient Descent.

    Tracks per-parameter utility (how much each weight contributes to loss
    reduction) and perturbs low-utility weights with noise, allowing them
    to be repurposed for new tasks while protecting high-utility weights.

    Arguments:
        lr:           Learning rate.
        weight_decay: AdamW-style weight decay.
        beta_utility: EMA decay for utility tracking (default 0.999).
        sigma:        Scale of perturbation noise (default 0.001).
    """
    def __init__(self, params, lr=1e-3, weight_decay=0.001,
                 beta_utility=0.999, sigma=0.001):
        defaults = dict(lr=lr, weight_decay=weight_decay,
                        beta_utility=beta_utility, sigma=sigma)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Pass 1: compute global max utility for normalisation
        global_max_util = torch.tensor(-torch.inf)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["avg_utility"] = torch.zeros_like(p.data)
                state["step"] += 1
                state["avg_utility"].mul_(group["beta_utility"]).add_(
                    -p.grad.data * p.data, alpha=1 - group["beta_utility"])
                current_max = state["avg_utility"].max()
                if current_max > global_max_util:
                    global_max_util = current_max

        # Pass 2: update params
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                bias_correction = 1 - group["beta_utility"] ** state["step"]
                noise = torch.randn_like(p.grad) * group["sigma"]
                scaled_utility = torch.sigmoid_(
                    (state["avg_utility"] / bias_correction) / global_max_util)
                p.data.mul_(1 - group["lr"] * group["weight_decay"]).add_(
                    (p.grad.data + noise) * (1 - scaled_utility),
                    alpha=-group["lr"])

        return loss


class SingleDeviceUPGDWithAuxAdam(torch.optim.Optimizer):
    """
    UPGD for backbone + AdamW for head/aux, matching Muon's interface.

    Usage:
        backbone_params = [p for p in model.backbone.parameters() if p.ndim >= 2]
        head_params     = list(model.head.parameters())
        aux_params      = [p for p in model.backbone.parameters() if p.ndim < 2]

        optimizer = SingleDeviceUPGDWithAuxAdam([
            dict(params=backbone_params, use_upgd=True,  lr=1e-3),
            dict(params=head_params,     use_upgd=False, lr=5e-4),
            dict(params=aux_params,      use_upgd=False, lr=5e-4),
        ])
    """
    def __init__(self, param_groups):
        for group in param_groups:
            assert "use_upgd" in group
            if group["use_upgd"]:
                group.setdefault("lr", 1e-3)
                group.setdefault("weight_decay", 0.001)
                group.setdefault("beta_utility", 0.999)
                group.setdefault("sigma", 0.001)
            else:
                group.setdefault("lr", 3e-4)
                group.setdefault("betas", (0.9, 0.95))
                group.setdefault("eps", 1e-8)
                group.setdefault("weight_decay", 0.01)
        super().__init__(param_groups, dict())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # ── UPGD groups: two-pass (utility tracking + update) ─────────
        # Pass 1: compute global max utility across all UPGD params
        global_max_util = torch.tensor(-torch.inf)
        for group in self.param_groups:
            if not group["use_upgd"]:
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["avg_utility"] = torch.zeros_like(p.data)
                state["step"] += 1
                state["avg_utility"].mul_(group["beta_utility"]).add_(
                    -p.grad.data * p.data, alpha=1 - group["beta_utility"])
                current_max = state["avg_utility"].max()
                if current_max > global_max_util:
                    global_max_util = current_max

        # Pass 2: UPGD update
        for group in self.param_groups:
            if not group["use_upgd"]:
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                bias_correction = 1 - group["beta_utility"] ** state["step"]
                noise = torch.randn_like(p.grad) * group["sigma"]
                scaled_utility = torch.sigmoid_(
                    (state["avg_utility"] / bias_correction) / global_max_util)
                p.data.mul_(1 - group["lr"] * group["weight_decay"]).add_(
                    (p.grad.data + noise) * (1 - scaled_utility),
                    alpha=-group["lr"])

        # ── Adam groups ───────────────────────────────────────────────
        for group in self.param_groups:
            if group["use_upgd"]:
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] = 0
                state["step"] += 1
                update = adam_update(p.grad, state["exp_avg"], state["exp_avg_sq"],
                                     state["step"], group["betas"], group["eps"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])

        return loss