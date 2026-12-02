"""
interventions/cl_methods/ewc.py
================================
Online EWC (Elastic Weight Consolidation) — Kirkpatrick et al., 2017.

Usage in domain-IL:
    After each task ends, call ewc.update(dataloader, device).
    During each subsequent task, add ewc.penalty() to the loss.

Online variant: Fisher matrices are *accumulated* across tasks
(equivalent to summing per-task EWC penalties, but memory-efficient).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Optional


class EWC:
    """
    Online EWC for domain-incremental learning.

    Args:
        model:      The neural network (must expose .backbone and .head).
        lambda_ewc: Regularisation strength.
        mode:       'online'  – accumulate Fisher across tasks (default).
                    'per_task'– keep per-task Fishers and sum penalties.
                    'online' is recommended for domain-IL (memory-constant).
    """

    def __init__(
        self,
        model: nn.Module,
        lambda_ewc: float = 5_000.0,
        mode: str = "online",
    ):
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.mode = mode

        # Accumulated (online) or per-task Fishers.
        self._fisher_accum: dict = {}    # name -> Tensor
        self._theta_star:   dict = {}    # name -> Tensor  (most recent snapshot)
        self._task_fishers: list = []    # list of {name->Tensor} (per_task mode)
        self._n_tasks_seen = 0

    # ------------------------------------------------------------------
    # penalty: call every training step when i_iter > 0
    # ------------------------------------------------------------------

    def penalty(self) -> torch.Tensor:
        """
        Returns the EWC regularisation term to add to the task loss.
        Zero on the first task (no prior to protect).
        """
        if not self._fisher_accum and not self._task_fishers:
            return torch.tensor(0.0,
                                device=next(self.model.parameters()).device)

        device = next(self.model.parameters()).device
        loss = torch.zeros(1, device=device)

        if self.mode == "online":
            for name, param in self.model.named_parameters():
                if name in self._fisher_accum:
                    F_i = self._fisher_accum[name].to(device)
                    th  = self._theta_star[name].to(device)
                    loss += (F_i * (param - th).pow(2)).sum()

        else:  # per_task
            for task_fisher, task_theta in self._task_fishers:
                for name, param in self.model.named_parameters():
                    if name in task_fisher:
                        F_i = task_fisher[name].to(device)
                        th  = task_theta[name].to(device)
                        loss += (F_i * (param - th).pow(2)).sum()

        return 0.5 * self.lambda_ewc * loss.squeeze()

    # ------------------------------------------------------------------
    # update: call at the END of each task, before moving to the next
    # ------------------------------------------------------------------

    def update(
        self,
        dataloader: DataLoader,
        device,
        n_samples: int = 1024,
    ) -> None:
        """
        Compute diagonal Fisher on up to `n_samples` examples
        from the just-finished task and accumulate.

        Args:
            dataloader: Training dataloader for the finished task.
                        Items may be (x, y) or (x, y, idx, chunk_idx).
            device:     Training device.
            n_samples:  Cap on how many samples to use for Fisher estimate.
                        1000–2000 is typically sufficient.
        """
        self.model.eval()

        # Snapshot current weights as θ*
        with torch.no_grad():
            theta_star = {
                n: p.data.clone().cpu()
                for n, p in self.model.named_parameters()
            }

        # Accumulate gradient² (empirical Fisher)
        new_fisher = {
            n: torch.zeros_like(p, device="cpu")
            for n, p in self.model.named_parameters()
        }

        total = 0
        for batch in dataloader:
            if total >= n_samples:
                break

            # Tolerate (x, y) or (x, y, idx, chunk_idx)
            inputs, labels = batch[0].to(device), batch[1].to(device)
            bs = inputs.size(0)

            self.model.zero_grad()
            outputs = self.model(inputs)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()

            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        new_fisher[name] += (
                            param.grad.data.pow(2).cpu() * bs
                        )
            total += bs

        if total > 0:
            for name in new_fisher:
                new_fisher[name] /= total

        # Accumulate or store per-task
        if self.mode == "online":
            for name in new_fisher:
                if name in self._fisher_accum:
                    self._fisher_accum[name] += new_fisher[name]
                else:
                    self._fisher_accum[name] = new_fisher[name]
            self._theta_star = theta_star
        else:
            self._task_fishers.append((new_fisher, theta_star))

        self._n_tasks_seen += 1
        self.model.train()

        mean_F = torch.cat([f.flatten() for f in new_fisher.values()]).mean().item()
        print(
            f"[EWC] task {self._n_tasks_seen} Fisher updated  "
            f"mean_F={mean_F:.3e}  samples={total}"
        )