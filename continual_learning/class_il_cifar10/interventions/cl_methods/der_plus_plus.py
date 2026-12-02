"""
interventions/cl_methods/der_plus_plus.py
==========================================
Dark Experience Replay++ (DER++) — Buzzega et al., NeurIPS 2020.

The buffer stores (x, y, logits) triples.  At each step two losses are added:

    alpha * MSE( f(x_buf), logits_stored )   ← soft distillation
    beta  * CE(  f(x_buf), y_buf          )   ← hard label replay (the ++)

The soft term preserves the output distribution the model had at storage time;
the hard term keeps the replayed labels accurate.  Both probe the SAME forward
pass on the buffered images, so the overhead is one extra forward per step.

Usage:
    der = DERPlusPlus(buffer_size=200, replay_batch_size=32,
                      alpha=0.1, beta=0.5)

    # Inside training loop – every step, every task:
    outputs = model(inputs)
    der.observe(inputs, labels, outputs)      # store BEFORE loss.backward()

    # Add DER++ losses for tasks > 0:
    if i_iter > 0:
        loss = loss + der.replay_loss(model, device)
"""

import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class LogitReservoirBuffer:
    """
    Reservoir buffer that stores (x, y, logits) triples.
    x, y, logits are kept on CPU.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._data: list = []   # list of (x, y, logits)
        self._n_seen = 0

    def add(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        logits: torch.Tensor,
    ) -> None:
        inputs_cpu = inputs.detach().cpu()
        labels_cpu = labels.detach().cpu()
        logits_cpu = logits.detach().cpu()

        for x, y, lg in zip(inputs_cpu, labels_cpu, logits_cpu):
            self._n_seen += 1
            entry = (x.clone(), y.clone(), lg.clone())
            if len(self._data) < self.capacity:
                self._data.append(entry)
            else:
                idx = random.randint(0, self._n_seen - 1)
                if idx < self.capacity:
                    self._data[idx] = entry

    def sample(
        self,
        batch_size: int,
        device,
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Returns (x_batch, y_batch, logits_batch) or (None, None, None)."""
        if not self._data:
            return None, None, None
        batch = random.sample(self._data, min(batch_size, len(self._data)))
        xs, ys, lgs = zip(*batch)
        return (
            torch.stack(xs).to(device),
            torch.stack(ys).to(device),
            torch.stack(lgs).to(device),
        )

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return (
            f"LogitReservoirBuffer(capacity={self.capacity}, "
            f"size={len(self._data)}, n_seen={self._n_seen})"
        )


class DERPlusPlus:
    """
    DER++ for domain-incremental learning.

    Args:
        buffer_size:        Maximum number of stored (x, y, logits) triples.
        replay_batch_size:  Number of buffer samples drawn per step.
        alpha:              Weight of the soft distillation (MSE) loss.
        beta:               Weight of the hard-label replay (CE) loss.
        temperature:        Optional softmax temperature applied to stored
                            logits before MSE (set >1 to soften targets).
                            Default 1.0 = no rescaling.
    """

    def __init__(
        self,
        buffer_size:       int   = 200,
        replay_batch_size: int   = 32,
        alpha:             float = 0.1,
        beta:              float = 0.5,
        temperature:       float = 1.0,
    ):
        self.buffer            = LogitReservoirBuffer(buffer_size)
        self.replay_batch_size = replay_batch_size
        self.alpha             = alpha
        self.beta              = beta
        self.temperature       = temperature
        self._n_replays        = 0

    # ------------------------------------------------------------------

    def observe(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        logits: torch.Tensor,
    ) -> None:
        """
        Store the current batch.

        Pass `logits` as the RAW model output (before softmax) obtained
        in the same forward pass used for computing the task loss.
        Call BEFORE loss.backward() to avoid keeping the computation graph.

        Called every step, regardless of task index.
        """
        self.buffer.add(inputs, labels, logits.detach())

    def replay_loss(
        self,
        model:  nn.Module,
        device,
    ) -> torch.Tensor:
        """
        Forward-pass the buffered images and compute:
            alpha * MSE(current_logits, stored_logits)
          + beta  * CE(current_logits, stored_labels)

        Returns 0 if the buffer is empty.
        """
        if len(self.buffer) == 0:
            return torch.tensor(0.0, device=device)

        rx, ry, rlg = self.buffer.sample(self.replay_batch_size, device)

        cur_logits = model(rx)

        # Soft distillation target
        if self.temperature != 1.0:
            rlg = rlg / self.temperature

        loss_soft = F.mse_loss(cur_logits, rlg)
        loss_hard = F.cross_entropy(cur_logits, ry)

        self._n_replays += 1
        return self.alpha * loss_soft + self.beta * loss_hard

    def __repr__(self) -> str:
        return (
            f"DERPlusPlus(buffer={self.buffer}, "
            f"replay_bs={self.replay_batch_size}, "
            f"alpha={self.alpha}, beta={self.beta})"
        )