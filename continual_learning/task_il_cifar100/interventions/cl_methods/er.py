"""
interventions/cl_methods/er.py
================================
Experience Replay (ER) with reservoir sampling.

Domain-IL variant: the label space is identical across all tasks,
so we replay raw (x, y) pairs with standard cross-entropy.

Usage:
    er = ER(buffer_size=200, replay_batch_size=32)

    # Inside the training loop, after every forward pass:
    er.observe(inputs, labels)                    # always, all tasks

    # Add replay loss for tasks > 0:
    if i_iter > 0:
        loss = loss + er.replay_loss(model, device, criterion)

No end-of-task hook needed – reservoir sampling maintains the buffer
continuously.
"""

import random
import torch
import torch.nn as nn
from typing import Optional, Tuple


class ReservoirBuffer:
    """
    Fixed-size circular buffer using Vitter's reservoir sampling.
    Each new sample replaces an existing one with probability size/n_seen,
    giving a uniform marginal distribution over all observed examples.

    Stores tensors on CPU to avoid GPU memory pressure.
    """

    def __init__(self, capacity: int):
        self.capacity  = capacity
        self._data: list = []   # list of (x: Tensor, y: Tensor)
        self._n_seen = 0

    def add(self, inputs: torch.Tensor, labels: torch.Tensor) -> None:
        """Add a batch of (x, y) pairs with reservoir sampling."""
        inputs_cpu = inputs.detach().cpu()
        labels_cpu = labels.detach().cpu()

        for x, y in zip(inputs_cpu, labels_cpu):
            self._n_seen += 1
            if len(self._data) < self.capacity:
                self._data.append((x.clone(), y.clone()))
            else:
                idx = random.randint(0, self._n_seen - 1)
                if idx < self.capacity:
                    self._data[idx] = (x.clone(), y.clone())

    def sample(
        self,
        batch_size: int,
        device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Sample a random mini-batch. Returns (None, None) if empty."""
        if not self._data:
            return None, None
        batch = random.sample(self._data, min(batch_size, len(self._data)))
        xs, ys = zip(*batch)
        return torch.stack(xs).to(device), torch.stack(ys).to(device)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return (
            f"ReservoirBuffer(capacity={self.capacity}, "
            f"size={len(self._data)}, n_seen={self._n_seen})"
        )


class ER:
    """
    Experience Replay for domain-incremental learning.

    The replay loss is simply CE on a mini-batch drawn from the buffer,
    scaled by `alpha` (default 1.0 → equal weight to current-task loss).

    Args:
        buffer_size:        Maximum number of stored examples.
        replay_batch_size:  Number of buffer samples drawn per step.
        alpha:              Weight of the replay CE loss.
    """

    def __init__(
        self,
        buffer_size:       int   = 200,
        replay_batch_size: int   = 32,
        alpha:             float = 1.0,
    ):
        self.buffer            = ReservoirBuffer(buffer_size)
        self.replay_batch_size = replay_batch_size
        self.alpha             = alpha
        self._n_replays        = 0

    # ------------------------------------------------------------------

    def observe(self, inputs: torch.Tensor, labels: torch.Tensor) -> None:
        """
        Add current-task samples to the buffer.
        Call every step, regardless of task index.
        """
        self.buffer.add(inputs, labels)

    def replay_loss(
        self,
        model:     nn.Module,
        device,
        criterion: nn.Module,
    ) -> torch.Tensor:
        """
        Draw a mini-batch from the buffer and return the CE loss.
        Returns 0 if the buffer is empty (first task).
        """
        if len(self.buffer) == 0:
            return torch.tensor(0.0, device=device)

        rx, ry = self.buffer.sample(self.replay_batch_size, device)
        out = model(rx)
        self._n_replays += 1
        return self.alpha * criterion(out, ry)

    def __repr__(self) -> str:
        return (
            f"ER(buffer={self.buffer}, "
            f"replay_bs={self.replay_batch_size}, alpha={self.alpha})"
        )