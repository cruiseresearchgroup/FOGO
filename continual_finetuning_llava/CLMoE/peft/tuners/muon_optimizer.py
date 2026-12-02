import os
import torch
import torch.distributed as dist
from torch import Tensor


def zeropower_via_newtonschulz5(G: Tensor, steps: int) -> Tensor:
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0.01, momentum=0.95, nesterov=True, ns_steps=5, rank=None, world_size=None):
        if (rank is None) or (world_size is None):
            raise Exception("world_size and rank params required, if you want to use this optimizer on a single GPU, pass rank=0 and world_size=1.")
        self.rank = rank
        self.world_size = world_size
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        params: list[Tensor] = [*params]
        param_groups = []
        for size in {p.numel() for p in params}:
            buf = torch.empty(world_size, size, dtype=torch.bfloat16, device="cuda")
            group = dict(
                params=[p for p in params if p.numel() == size],
                update_buffer=buf, 
                update_buffer_views=[buf[i] for i in range(world_size)])
            param_groups.append(group)
        super().__init__(param_groups, defaults)
        
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            update_buffer: Tensor = group["update_buffer"]
            update_buffer_views: list[Tensor] = group["update_buffer_views"]
            # generate weight updates in distributed fashion
            params: list[Tensor] = group["params"]
            handle = None
            params_world = None

            def update_prev():
                handle.wait()
                for p_world, g_world in zip(params_world, update_buffer_views):
                    p_world.mul_(1 - group["lr"] * group["weight_decay"])
                    p_world.add_(g_world.view_as(p_world), 
                                 alpha=-group["lr"] * 0.2 * max(p_world.size(-2), p_world.size(-1))**0.5)

            for base_i in range(len(params))[::self.world_size]:
                if base_i + self.rank < len(params):
                    p = params[base_i + self.rank]
                    g = p.grad
                    assert g is not None

                    state = self.state[p]

                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)

                    buf: Tensor = state["momentum_buffer"]
                    buf.lerp_((g), 1 - group["momentum"])

                    g = g.lerp_(buf, group["momentum"]) if group["nesterov"] else buf

                    if g.ndim == 4: # for the case of conv filters
                        g = g.view(len(g), -1)
                    
                    g = zeropower_via_newtonschulz5(g, steps=group["ns_steps"]).flatten()
                    
                    g = g.to(update_buffer.dtype)

                else:
                    g = update_buffer_views[self.rank]
                if base_i > 0:
                    update_prev()
                handle = dist.all_gather_into_tensor(update_buffer, g, async_op=True)
                params_world = params[base_i : base_i + self.world_size]
            update_prev()


# ---------------------------------------------------------------------------
# MuonForHF — HuggingFace Trainer-compatible wrapper
# ---------------------------------------------------------------------------

class MuonForHF(torch.optim.Optimizer):
    """
    Wraps Muon + AdamW so HF Trainer / LR schedulers see a single
    torch.optim.Optimizer-compatible object.

    2-D weight matrices (ndim==2, both dims>=2) go to Muon;
    everything else (biases, LayerNorm, embeddings) goes to AdamW.

    Args:
        param_groups: HF-style list of {"params": [...], "weight_decay": float, ...}
        lr: learning rate for both Muon and AdamW
        weight_decay: default WD (overridden per-group if set in group dict)
        momentum: Muon Nesterov momentum
        ns_steps: Newton-Schulz iteration count
        adamw_betas: AdamW beta pair
        adamw_eps: AdamW epsilon
    """

    def __init__(
        self,
        param_groups,
        lr: float = 2e-4,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        ns_steps: int = 5,
        adamw_betas: tuple = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

        muon_params = []
        adamw_groups = []

        for group in param_groups:
            wd = group.get("weight_decay", weight_decay)
            group_lr = group.get("lr", lr)
            adamw_group_params = []

            for p in group["params"]:
                is_matrix = (p.ndim == 2 and p.size(0) >= 2 and p.size(1) >= 2)
                if is_matrix:
                    muon_params.append(p)
                else:
                    adamw_group_params.append(p)

            if adamw_group_params:
                adamw_groups.append({
                    "params": adamw_group_params,
                    "weight_decay": wd,
                    "lr": group_lr,
                })

        self.muon = Muon(
            muon_params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            ns_steps=ns_steps,
            rank=rank,
            world_size=world_size,
        )

        self.adamw = torch.optim.AdamW(
            adamw_groups if adamw_groups else [{"params": [], "weight_decay": 0.0}],
            lr=lr,
            betas=adamw_betas,
            eps=adamw_eps,
            weight_decay=0.0,  # WD already embedded per-group above
        )

        # Call super().__init__ with all params so isinstance(opt, Optimizer) passes.
        # We then override param_groups with the actual split groups so that
        # LR schedulers can set lr on each group correctly.
        all_params = muon_params + [p for g in adamw_groups for p in g["params"]]
        super().__init__(all_params, {"lr": lr})
        self.param_groups = self.muon.param_groups + self.adamw.param_groups

    def step(self, closure=None):
        self.muon.step()
        self.adamw.step(closure)

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state_dict):
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])

    def __repr__(self):
        n_muon = sum(p.numel() for g in self.muon.param_groups for p in g["params"])
        n_adamw = sum(p.numel() for g in self.adamw.param_groups for p in g["params"])
        return f"MuonForHF(muon_params={n_muon:,}, adamw_params={n_adamw:,})"


