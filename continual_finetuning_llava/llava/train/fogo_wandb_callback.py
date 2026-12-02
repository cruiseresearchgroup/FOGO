"""
FOGOWandbCallback v3 — Track ONLY persistent codebook state, not transient momentum.

Momentum (B_slow, B_fast) is reset per task via set_task() — it's NOT part of
the continual learning state and should not be counted as FOGO overhead.

Usage:
    trainer = LLaVATrainer(...)
    trainer.add_callback(FOGOWandbCallback(trainer, log_every_n_steps=50))
    trainer.add_callback(FOGOTaskTransitionCallback(trainer))
    trainer.train()
"""

import torch
from transformers import TrainerCallback, TrainerState, TrainerControl
from transformers.training_args import TrainingArguments
from typing import Optional, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import Trainer

try:
    from CLMoE.peft.tuners.fogo_optimizer import FOGOForHF
except ImportError:
    FOGOForHF = None


# =====================================================================
# Resolve FOGO from trainer
# =====================================================================

def _find_fogo_from_trainer(trainer: "Trainer"):
    """Reliably find FOGO optimizer. Works after create_optimizer()."""
    fogo = getattr(trainer, "_fogo_optimizer", None)
    if fogo is not None:
        return fogo
    opt = getattr(trainer, "optimizer", None)
    for _ in range(8):
        if opt is None:
            break
        cls_name = type(opt).__name__
        if cls_name in ("FOGOForHF", "FOGOForLLaVA", "FOGOOptimizer"):
            return opt
        if FOGOForHF is not None and isinstance(opt, FOGOForHF):
            return opt
        opt = getattr(opt, "optimizer", None)
    return None


# =====================================================================
# Memory: ONLY persistent codebook state (NO momentum)
# =====================================================================

def compute_codebook_memory(fogo) -> Dict[str, float]:
    """
    GPU memory (MB) of persistent FOGO state ONLY:
      - codebook centroids (c)
      - codebook EMA buffers (S, N)
      - frozen bank (centroids + importance per task)
      - frozen basis Q
      - c_start snapshot (only during training)
      - projection matrices (Pi, inv_I_2lM)

    Does NOT include momentum buffers (B_slow, B_fast, exp_avg, exp_avg_sq)
    because those are transient — reset every task via set_task().
    """
    def _mb(t: torch.Tensor) -> float:
        return t.nelement() * t.element_size() / (1024 ** 2)

    mem = {
        "centroids_mb": 0.0,        # c: active codebook
        "ema_buffers_mb": 0.0,      # S + N: running stats
        "frozen_bank_mb": 0.0,      # frozen centroids + importance (grows per task)
        "frozen_basis_Q_mb": 0.0,   # QR decomposition of frozen bank
        "c_start_mb": 0.0,          # task-start snapshot (temporary)
        "projections_mb": 0.0,      # Pi + inv_I_2lM (static after init)
    }

    n_frozen_centroids = 0
    n_frozen_tasks = 0

    for cb_key, cb in fogo._codebooks.items():
        stage_key, d, C = cb_key

        mem["centroids_mb"] += _mb(cb.c)
        mem["ema_buffers_mb"] += _mb(cb.S) + _mb(cb.N)

        if cb.c_start is not None:
            mem["c_start_mb"] += _mb(cb.c_start)

        if cb.frozen_basis_Q is not None:
            mem["frozen_basis_Q_mb"] += _mb(cb.frozen_basis_Q)

        for fs in cb.frozen_bank:
            mem["frozen_bank_mb"] += _mb(fs.centroids) + _mb(fs.importance)
            n_frozen_centroids += fs.centroids.size(0)

        n_frozen_tasks = max(n_frozen_tasks,
                             len(set(fs.task_id for fs in cb.frozen_bank)))

    for ps in fogo._projections.values():
        mem["projections_mb"] += _mb(ps.Pi) + _mb(ps.inv_I_2lM)

    mem["total_persistent_mb"] = sum(mem.values())
    mem["n_frozen_centroids"] = float(n_frozen_centroids)
    mem["n_frozen_tasks"] = float(n_frozen_tasks)

    return mem


def print_codebook_sizes(fogo, header: str = "") -> Dict[str, float]:
    """
    Print a clear table of codebook sizes before/after a task.
    Returns the memory dict for logging.
    """
    mem = compute_codebook_memory(fogo)

    sep = "─" * 72
    print(f"\n{sep}")
    if header:
        print(f"  {header}")
    print(f"  FOGO Codebook Memory — task={fogo._task_counter}")
    print(sep)
    print(f"  {'Component':<30} {'Size (MB)':>12} {'Note':>25}")
    print(f"  {'─'*30} {'─'*12} {'─'*25}")

    notes = {
        "centroids_mb":       f"{len(fogo._codebooks)} codebooks",
        "ema_buffers_mb":     "S + N (running stats)",
        "frozen_bank_mb":     f"{int(mem['n_frozen_centroids'])} centroids, "
                              f"{int(mem['n_frozen_tasks'])} tasks",
        "frozen_basis_Q_mb":  "QR basis (recomputed)",
        "c_start_mb":         "snapshot (cleared after freeze)",
        "projections_mb":     f"{len(fogo._projections)} Pi matrices",
    }

    for key in ["centroids_mb", "ema_buffers_mb", "frozen_bank_mb",
                "frozen_basis_Q_mb", "c_start_mb", "projections_mb"]:
        val = mem[key]
        note = notes.get(key, "")
        label = key.replace("_mb", "").replace("_", " ").title()
        print(f"  {label:<30} {val:>10.4f} MB   {note}")

    print(f"  {'─'*30} {'─'*12}")
    print(f"  {'TOTAL PERSISTENT':<30} {mem['total_persistent_mb']:>10.4f} MB")
    print(sep + "\n")

    return mem


# =====================================================================
# WandB Callback
# =====================================================================

class FOGOWandbCallback(TrainerCallback):
    """
    Logs FOGO codebook health + persistent memory to wandb.
    Does NOT log transient momentum — only what survives across tasks.
    """

    def __init__(self, trainer: "Trainer", log_every_n_steps: int = 50,
                 log_memory: bool = True):
        super().__init__()
        self._trainer = trainer
        self._fogo = None
        self._log_every = log_every_n_steps
        self._log_memory = log_memory
        self._resolved = False

    def _resolve(self):
        if self._resolved:
            return
        self._fogo = _find_fogo_from_trainer(self._trainer)
        if self._fogo is not None:
            self._resolved = True

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self._log_every != 0:
            return

        self._resolve()
        if self._fogo is None:
            return

        fogo = self._fogo
        logs: Dict[str, float] = {}

        # ── Global ──
        logs["fogo/step_count"] = fogo._step_count
        logs["fogo/task_id"] = fogo._task_counter
        logs["fogo/n_codebooks"] = len(fogo._codebooks)

        n_frozen = sum(
            sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            for cb in fogo._codebooks.values()
        )
        logs["fogo/frozen_total"] = n_frozen

        # ── Per-stage codebook health ──
        cb_stats = fogo.get_codebook_stats()
        for tag, info in cb_stats.items():
            p = f"fogo/cb/{tag}"
            logs[f"{p}/alive"]       = info["alive"]
            logs[f"{p}/util"]        = info["utilisation"]
            logs[f"{p}/u_ema"]       = info["u_ema"]
            logs[f"{p}/N_mean"]      = info["N_mean"]
            logs[f"{p}/N_cv"]        = info["N_cv"]
            logs[f"{p}/r_bar"]       = info["r_bar"]
            logs[f"{p}/decor_shift"] = info["decor_shift"]
            logs[f"{p}/resets"]      = info["resets_total"]
            logs[f"{p}/frozen"]      = info["n_frozen"]
            logs[f"{p}/frz_sat"]     = info["frozen_saturation"]

        # ── Aggregate health ──
        if cb_stats:
            vals = list(cb_stats.values())
            logs["fogo/health/mean_util"]   = sum(v["utilisation"]       for v in vals) / len(vals)
            logs["fogo/health/mean_r_bar"]  = sum(v["r_bar"]            for v in vals) / len(vals)
            logs["fogo/health/max_frz_sat"] = max(v["frozen_saturation"] for v in vals)
            logs["fogo/health/min_alive"]   = min(v["alive"]            for v in vals)

        # ── Persistent memory only (NO momentum) ──
        if self._log_memory:
            mem = compute_codebook_memory(fogo)
            for k, v in mem.items():
                logs[f"fogo/mem/{k}"] = v

        try:
            import wandb
            if wandb.run is not None:
                wandb.log(logs, step=state.global_step)
        except ImportError:
            pass


class FOGOTaskTransitionCallback(TrainerCallback):
    """Logs codebook snapshot + memory table at task boundary."""

    def __init__(self, trainer: "Trainer"):
        super().__init__()
        self._trainer = trainer

    def on_train_end(self, args, state, control, **kwargs):
        fogo = _find_fogo_from_trainer(self._trainer)
        if fogo is None:
            return

        # Print codebook sizes to stdout
        mem = print_codebook_sizes(fogo, header="Task End — Final Codebook State")

        # Log to wandb
        try:
            import wandb
            if wandb.run is None:
                return
        except ImportError:
            return

        g0 = fogo.param_groups[0]
        rst_thr = float(g0["reset_threshold"])

        rows = []
        for cb_key, cb in fogo._codebooks.items():
            stage_key, d, C = cb_key
            alive = int((cb.N > rst_thr).sum().item())
            n_frz = sum(fs.centroids.size(0) for fs in cb.frozen_bank)
            rank = cb.frozen_basis_Q.shape[1] if cb.frozen_basis_Q is not None else 0
            rows.append([
                fogo._task_counter, stage_key, d, C, alive,
                round(cb.u_ema, 4), round(cb.r_bar, 4),
                cb.total_resets, n_frz, rank, round(rank / max(d, 1), 4),
            ])

        cols = ["task", "stage", "d", "C", "alive", "u_ema", "r_bar",
                "resets", "frozen", "frz_rank", "frz_sat"]
        wandb.log({
            f"fogo/snapshot_task_{fogo._task_counter}": wandb.Table(columns=cols, data=rows),
            **{f"fogo/task_end/{k}": v for k, v in mem.items()},
        })
        print(f"[FOGOTaskTransition] Task {fogo._task_counter} snapshot → wandb")