"""
train.py — two benchmarks:

  normal
    Single chunk, full dataset, standard training from scratch.

  class_incremental
    True class-IL, no replay. Evaluates at end of every task.

Logging structure:
  Per-epoch:
    train/acc, train/loss
    test/acc_task  (current task's OWN classes only — uses test_task())
    test/acc_full  (all seen classes so far — uses test(full=False))
    lr/group_{k}   (one per param group)
    grad/norm_mean, grad/norm_max
    eff/epoch_time_s, eff/steps_per_s, eff/peak_mem_mb
    weights/norm_mean_{backbone|head}, weights/norm_std_{backbone|head}
    FOGO: all cb/* metrics from step()

  End-of-task (class_incremental):
    task_summary/task_{i}/acc_task        — task i's own classes
    task_summary/task_{i}/acc_full        — cumulative seen classes
    task_summary/task_{i}/acc_on_t{j}    — accuracy on each task j's OWN classes
    task_summary/task_{i}/time_s
    cl/avg_acc, cl/forgetting, cl/bwt    (once ≥2 tasks done)
    cl/avg_acc_so_far                    — mean of per-task accuracies (correct definition)

  Final (class_incremental):
    final/acc_full, cl/avg_acc, cl/forgetting, cl/bwt

  wandb.config (once at init):
    model/params_total, trainable, backbone, head
    model/flops_forward  (via torchinfo if installed)
    n_tasks
    optim/* hyperparams
"""

import gc
import sys
import time
import torch
import wandb
from tqdm import tqdm
import numpy as np
from copy import deepcopy
from typing import Dict, List, Optional

from models import (get_resnet18_CIFAR10, get_resnet18_CIFAR100,
                    get_resnet18_TinyImageNet, get_TinyViT_CIFAR100,
                    get_VGG16_TinyImageNet)
from task import TASKS

from interventions.node_reset.redo import ReDO
from interventions.node_reset.cbp import CBP
from interventions.node_reset.snr import SNR
from interventions.shrink_and_perturb import shrink_and_perturb
from interventions.dash import dash
from interventions.parseval import parseval_loss
from interventions.fire import fire
from interventions.muon import SingleDeviceMuonWithAuxAdam
from interventions.fogo import get_fogo_optimizer
from interventions.cl_methods import EWC, ER, DERPlusPlus


# ══════════════════════════════════════════════════════════════════════════════
#  Logging helpers
# ══════════════════════════════════════════════════════════════════════════════

def count_params(model) -> Dict[str, int]:
    return {
        'total':     sum(p.numel() for p in model.parameters()),
        'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'backbone':  sum(p.numel() for p in model.backbone.parameters()),
        'head':      sum(p.numel() for p in model.head.parameters()),
    }

def estimate_flops(model, cfg, device) -> Optional[float]:
    try:
        from torchinfo import summary
        shape = {'CIFAR10': (1,3,32,32), 'CIFAR100': (1,3,32,32),
                 'TinyImageNet': (1,3,64,64)}[cfg.task]
        s = summary(model, input_size=shape, verbose=0,
                    device=device, col_names=())
        return float(s.total_mult_adds)
    except Exception:
        return None


def log_weight_norms(model) -> Dict[str, float]:
    out = {}
    for loc, mod in [('backbone', model.backbone), ('head', model.head)]:
        vals = [p.data.norm().item() for p in mod.parameters() if p.ndim >= 2]
        if vals:
            out[f'weights/norm_mean_{loc}'] = float(np.mean(vals))
            out[f'weights/norm_std_{loc}']  = float(np.std(vals))
    return out


def optimizer_hparams(optimizer, cfg) -> Dict:
    out: Dict = {}
    name = cfg.optimizer

    if name == 'adam':
        pg = optimizer.param_groups[0]
        out['optim/lr']           = pg['lr']
        out['optim/weight_decay'] = pg.get('weight_decay', 0.0)
        b = pg.get('betas', (0.9, 0.999))
        out['optim/beta1'] = b[0]; out['optim/beta2'] = b[1]
        out['optim/eps']   = pg.get('eps', 1e-8)

    elif name == 'muon':
        for pg in optimizer.param_groups:
            if pg.get('use_muon'):
                out['optim/muon_lr']       = pg['lr']
                out['optim/muon_momentum'] = pg.get('momentum', 0.95)
                out['optim/muon_wd']       = pg.get('weight_decay', 0.0)
            else:
                out['optim/adam_lr'] = pg['lr']
                b = pg.get('betas', (0.9, 0.95))
                out['optim/adam_beta1'] = b[0]; out['optim/adam_beta2'] = b[1]

    elif name == 'fogo':
        fogo_cfg = cfg.fogo if hasattr(cfg, 'fogo') else {}
        for k, v in fogo_cfg.items():
            if isinstance(v, (int, float, bool)):
                out[f'optim/fogo_{k}'] = float(v)
        for pg in optimizer.param_groups:
            if 'momentum' in pg:
                out['optim/fogo_lr'] = pg['lr']
                out['optim/fogo_wd'] = pg.get('weight_decay', 0.0)
            else:
                out['optim/adam_lr'] = pg['lr'] / 10.0

    return out

def compute_cl_metrics(
    task_acc_matrix: List[List[float]],
    best_acc_per_task: Dict[int, float],
) -> Dict[str, float]:
    n = len(task_acc_matrix)
    if n < 2:
        return {}

    last = task_acc_matrix[-1]

    # mean accuracy over all seen tasks: T0..T{n-1}
    avg_acc_seen = float(np.mean(last[:n]))

    forget_list = []
    bwt_list = []
    for j in range(n):
        acc_now = last[j] if j < len(last) else 0.0
        best_ever = best_acc_per_task.get(j, task_acc_matrix[j][j])
        acc_when_learned = task_acc_matrix[j][j]

        forget_list.append(best_ever - acc_now)
        bwt_list.append(acc_now - acc_when_learned)

    intransigence = 1.0 - last[-1] if last else 0.0

    return {
        'cl/avg_acc':        avg_acc_seen,
        'cl/avg_acc_seen':   avg_acc_seen,
        'cl/forgetting':     float(np.mean(forget_list)) if forget_list else 0.0,
        'cl/bwt':            float(np.mean(bwt_list))    if bwt_list    else 0.0,
        'cl/intransigence':  intransigence,
        'cl/n_tasks_done':   float(n),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Optimizer / model factories
# ══════════════════════════════════════════════════════════════════════════════

def get_optimizer(model, cfg, saved_codebooks=None, task_id=0):
    if cfg.optimizer == 'fogo':
        fogo_cfg = cfg.fogo if hasattr(cfg, 'fogo') else {}
        return get_fogo_optimizer(
            model, model_type=cfg.model, lr=cfg.lr,
            codebook_state_dict=saved_codebooks,
            task_id         = task_id,
            gamma_lt        = fogo_cfg.get('gamma_lt',           0.80),
            K_frz           = fogo_cfg.get('K_frz',              32),
            codebook_size   = fogo_cfg.get('codebook_size',      128),
            proj_dim        = fogo_cfg.get('proj_dim',           256),
            momentum        = fogo_cfg.get('momentum',           0.95),
            momentum_fast   = fogo_cfg.get('momentum_fast',      0.15),
            ns_steps_slow   = fogo_cfg.get('ns_steps_slow',      5),
            ns_steps_fast   = fogo_cfg.get('ns_steps_fast',      5),
            beta_ema        = fogo_cfg.get('beta_ema',           0.97),
            epsilon_st      = fogo_cfg.get('epsilon_st',         0.15),
            gamma_hi        = fogo_cfg.get('gamma_hi',           0.01),
            gamma_st_min    = fogo_cfg.get('gamma_st_min',       0.15),
            gamma_st_max    = fogo_cfg.get('gamma_st_max',       0.60),
            lambda_hi       = fogo_cfg.get('lambda_hi',          0.10),
            beta_r          = fogo_cfg.get('beta_r',             0.95),
            kappa           = fogo_cfg.get('kappa',              0.20),
            epsilon_lt      = fogo_cfg.get('epsilon_lt',         0.05),
            lambda_c        = fogo_cfg.get('lambda_c',           0.075),
            top_r           = fogo_cfg.get('top_r',              4),
            tau_plus        = fogo_cfg.get('tau_plus',           1.0),
            tau_minus       = fogo_cfg.get('tau_minus',          1.0),
            xi              = fogo_cfg.get('xi',                 0.3),
            lambda_prox     = fogo_cfg.get('lambda_prox',        1.0),
            reset_threshold = fogo_cfg.get('reset_threshold',    0.1),
            reset_every     = fogo_cfg.get('reset_every',        200),
            update_scale = fogo_cfg.get('update_scale', 0.2),
            log_every       = fogo_cfg.get('log_every',          100),

            replay_enable   = fogo_cfg.get('replay_enable', False),
            replay_batch_size = fogo_cfg.get('replay_batch_size', 8),
            replay_strength = fogo_cfg.get('replay_strength', 0.05),
            replay_rho      = fogo_cfg.get('replay_rho', 5.0),
            replay_trigger_only = fogo_cfg.get('replay_trigger_only', True),
            replay_min_cos  = fogo_cfg.get('replay_min_cos', 0.05),

            head_codebook_size = fogo_cfg.get('head_codebook_size', 32),
            head_proj_dim      = fogo_cfg.get('head_proj_dim', 64),
            head_gamma_lt      = fogo_cfg.get('head_gamma_lt', 0.5),
            head_K_frz         = fogo_cfg.get('head_K_frz', 8),
            head_update_scale  = fogo_cfg.get('head_update_scale', 0.01),

            cb_compress_strategy = fogo_cfg.get('cb_compress_strategy', 'importance'),
            cb_usage_weight      = fogo_cfg.get('cb_usage_weight', 1.0),
            cb_uniqueness_weight = fogo_cfg.get('cb_uniqueness_weight', 1.0),
            cb_drift_weight      = fogo_cfg.get('cb_drift_weight', 1.0),
        )

    if cfg.optimizer == 'muon':
        if cfg.model == 'RESNET18':
            muon_p = [p for p in model.backbone.parameters()
                      if p.ndim == 4 and p.requires_grad]
            adam_p = ([p for p in model.backbone.parameters()
                       if p.ndim < 4 and p.requires_grad]
                      + list(model.head.parameters()))
        elif cfg.model == 'TinyViT':
            muon_p = [p for p in model.backbone.parameters()
                      if p.ndim == 2 and p.requires_grad]
            adam_p = ([p for p in model.backbone.parameters()
                       if p.ndim != 2 and p.requires_grad]
                      + list(model.head.parameters()))
        elif cfg.model == 'VGG16':
            muon_p = [p for p in model.backbone.parameters()
                      if p.ndim >= 2 and p.requires_grad]
            adam_p = ([p for p in model.backbone.parameters()
                       if p.ndim < 2 and p.requires_grad]
                      + list(model.head.parameters()))
        else:
            raise NotImplementedError(f"Muon not configured for {cfg.model}")
        return SingleDeviceMuonWithAuxAdam([
            dict(params=muon_p, use_muon=True,  lr=cfg.lr),
            dict(params=adam_p, use_muon=False, lr=cfg.lr, betas=(0.9, 0.95)),
        ])

    return torch.optim.Adam(model.parameters(), lr=cfg.lr)


class LogitAdjustedCE(torch.nn.Module):
    """
    Cross-entropy with an additive prior correction on the logits:

        loss = CE(z + tau * log(pi), y),   pi = class prior from TRAIN counts

    tau = 1.0 recovers Balanced Softmax (Ren et al. 2020); the general form is
    Logit Adjustment (Menon et al. 2021). Both are near-free baselines for
    long-tailed training — no resampling, no two-stage schedule.
    """

    def __init__(self, class_counts, tau: float = 1.0):
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        prior  = counts / counts.sum()
        self.register_buffer('adjust', tau * torch.log(prior + 1e-12))
        self.tau = tau

    def forward(self, logits, targets):
        return torch.nn.functional.cross_entropy(
            logits + self.adjust.to(logits.device), targets)


def build_criterion(cfg, task, device):
    loss_type = getattr(cfg, 'loss_type', 'ce')
    if loss_type == 'ce':
        return torch.nn.CrossEntropyLoss()

    counts = getattr(task, 'class_counts', None)
    if counts is None:
        print(f"[loss] loss_type='{loss_type}' requires split_strategy='long_tail' "
              f"— falling back to plain CE.")
        return torch.nn.CrossEntropyLoss()

    tau = 1.0 if loss_type == 'balanced_softmax' else float(getattr(cfg, 'la_tau', 1.0))
    print(f"[loss] {loss_type}  tau={tau}")
    return LogitAdjustedCE(counts, tau=tau).to(device)


def parse_rare_classes(spec, n_classes):
    """
    Parse the --rare-classes spec into an explicit class list.

    Accepted forms:
      '6,8'        explicit list
      '4-8'        inclusive range  -> [4,5,6,7,8]
      '50-99'      inclusive range
      'half'       upper half of the label space (CIFAR-10 -> 5..9,
                   CIFAR-100 -> 50..99). This is the direct scaling of the
                   CIFAR-10 protocol to datasets with more classes: keep the
                   fraction of rare classes fixed rather than the count.
      'first:N'    the first N classes
      'last:N'     the last N classes
    """
    spec = str(spec).strip().lower()

    if spec == 'half':
        return list(range(n_classes // 2, n_classes))
    if spec.startswith('first:'):
        n = int(spec.split(':')[1])
        return list(range(min(n, n_classes)))
    if spec.startswith('last:'):
        n = int(spec.split(':')[1])
        return list(range(max(n_classes - n, 0), n_classes))

    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-')
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    out = sorted(set(out))
    assert out and max(out) < n_classes, \
        f"rare_classes '{spec}' out of range for {n_classes}-class dataset"
    return out


N_CLASSES = {'CIFAR10': 10, 'CIFAR100': 100, 'TinyImageNet': 200}


def build_model(cfg):
    if cfg.model == 'RESNET18':
        if cfg.task == 'CIFAR10':       return get_resnet18_CIFAR10()
        if cfg.task == 'CIFAR100':      return get_resnet18_CIFAR100()
        if cfg.task == 'TinyImageNet':  return get_resnet18_TinyImageNet()
        raise ValueError(f"RESNET18 has no builder for task {cfg.task}")
    if cfg.model == 'TinyViT':
        assert cfg.task == 'CIFAR100';      return get_TinyViT_CIFAR100()
    if cfg.model == 'VGG16':
        assert cfg.task == 'TinyImageNet';  return get_VGG16_TinyImageNet()
    raise ValueError(f"Unknown model: {cfg.model}")


# ══════════════════════════════════════════════════════════════════════════════
#  CLI / device helpers
# ══════════════════════════════════════════════════════════════════════════════

def _normalize_device_string(device_value):
    if device_value is None:
        return None
    device_str = str(device_value).strip()
    if device_str == "":
        return None
    low = device_str.lower()
    if low in {"auto", "none"}:
        return None
    if low.isdigit():
        return f"cuda:{low}"
    if low == "gpu":
        return "cuda"
    return low


def resolve_device(cfg) -> torch.device:
    requested = _normalize_device_string(getattr(cfg, 'device', None))
    use_gpu_flag = bool(getattr(cfg, 'GPU', False))

    if requested is None and use_gpu_flag:
        requested = 'cuda'
    if requested is None:
        requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():
        print(f"[Warning] Requested device '{requested}' but CUDA is unavailable. Falling back to CPU.")
        requested = 'cpu'

    return torch.device(requested)


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main(cfg):
    cfg.print()
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device     = resolve_device(cfg)
    dominant_ratio = getattr(cfg, 'dominant_ratio', 0.8)
    split_strategy = getattr(cfg, 'split_strategy', 'random')
    rare_ratio     = getattr(cfg, 'rare_ratio', 0.1)
    rare_classes_str = getattr(cfg, 'rare_classes', '6,8')
    rare_classes   = parse_rare_classes(rare_classes_str, N_CLASSES[cfg.task])
    if split_strategy == 'class_rare':
        print(f"[class_rare] {cfg.task}: {len(rare_classes)} rare / "
              f"{N_CLASSES[cfg.task] - len(rare_classes)} non-rare  "
              f"keep={rare_ratio:.0%}  spec='{rare_classes_str}'")
    imbalance_factor = int(getattr(cfg, 'imbalance_factor', 100))
    imbalance_type   = getattr(cfg, 'imbalance_type', 'exp')
    task       = TASKS[cfg.task](benchmark=cfg.benchmark, seed=cfg.seed,
                                 dominant_ratio=dominant_ratio,
                                 split_strategy=split_strategy,
                                 rare_classes=rare_classes,
                                 rare_ratio=rare_ratio,
                                 imbalance_factor=imbalance_factor,
                                 imbalance_type=imbalance_type)
    model      = build_model(cfg).to(device)
    init_model = deepcopy(model)
    criterion  = build_criterion(cfg, task, device)
    is_long_tail = (cfg.benchmark == 'toy_imbalanced'
                    and split_strategy == 'long_tail')

    print(f"Device: {device}  |  Tasks: {task.n_chunks}  |  "
          f"Params: {count_params(model)['total']:,}")

    # intervention handles
    if cfg.redo['enable']:
        redo_handle = ReDO(model, period=cfg.redo['period'],
                           threshold=cfg.redo['threshold'])
    if cfg.cbp['enable']:
        cbp_handle = CBP(model, period=1,
                         replacement_rate=cfg.cbp['replacement_rate'],
                         maturity_threshold=cfg.cbp['maturity_threshold'])
    if cfg.snr['enable']:
        snr_handle = SNR(model, period=1,
                         threshold_reset_freq=cfg.snr['tau_reset_freq'],
                         threshold_percentile=cfg.snr['tau_percentile'])

    # ── CL method handles ─────────────────────────────────────────────────────
    if cfg.ewc['enable']:
        ewc_handle = EWC(model,
                         lambda_ewc=cfg.ewc['lambda'],
                         mode=cfg.ewc['mode'])
        print(f"[CL] EWC  lambda={cfg.ewc['lambda']}  mode={cfg.ewc['mode']}")

    if cfg.er['enable']:
        er_handle = ER(buffer_size=cfg.er['buffer_size'],
                       replay_batch_size=cfg.er['replay_batch_size'],
                       alpha=cfg.er['alpha'])
        print(f"[CL] ER  buffer={cfg.er['buffer_size']}  "
              f"replay_bs={cfg.er['replay_batch_size']}  alpha={cfg.er['alpha']}")

    if cfg.der_plus_plus['enable']:
        der_handle = DERPlusPlus(
            buffer_size=cfg.der_plus_plus['buffer_size'],
            replay_batch_size=cfg.der_plus_plus['replay_batch_size'],
            alpha=cfg.der_plus_plus['alpha'],
            beta=cfg.der_plus_plus['beta'],
            temperature=cfg.der_plus_plus['temperature'])
        print(f"[CL] DER++  buffer={cfg.der_plus_plus['buffer_size']}  "
              f"alpha={cfg.der_plus_plus['alpha']}  beta={cfg.der_plus_plus['beta']}")

    # ── wandb init ────────────────────────────────────────────────────────────
    pc    = count_params(model)
    flops = estimate_flops(model, cfg, device)
    print(f"\n{'─'*60}")
    print(f"  {cfg.benchmark.upper()}  |  {cfg.task} / {cfg.model}  |  optimizer={cfg.optimizer}")
    print(f"  device={device}  |  tasks={task.n_chunks}  |  epochs/task={cfg.n_epochs}")
    print(f"  params={pc['total']:,}  (backbone={pc['backbone']:,}  head={pc['head']:,})")
    if flops:
        print(f"  flops/forward={flops/1e9:.2f}G")
    print(f"{'─'*60}\n")

    wandb.init(
        project=f"{cfg.benchmark}_{cfg.task}_{cfg.model}",
        name=f"{cfg.optimizer}_seed{cfg.seed}",
        config=cfg,
        mode="disabled" if cfg.disable_wandb else "online",
    )
    wandb.config.update({
        'model/params_total':     pc['total'],
        'model/params_trainable': pc['trainable'],
        'model/params_backbone':  pc['backbone'],
        'model/params_head':      pc['head'],
        'model/flops_forward':    flops if flops else -1,
        'runtime/device_requested': getattr(cfg, 'device', None),
        'runtime/device_used':      str(device),
        'runtime/gpu_flag':         bool(getattr(cfg, 'GPU', False)),
        'n_tasks':                  task.n_chunks,
        'dominant_ratio':           dominant_ratio if cfg.benchmark == 'toy_imbalanced' else -1,
        'split_strategy':           split_strategy if cfg.benchmark == 'toy_imbalanced' else 'n/a',
        'imbalance_factor':         imbalance_factor if is_long_tail else -1,
        'imbalance_type':           imbalance_type if is_long_tail else 'n/a',
        'loss_type':                getattr(cfg, 'loss_type', 'ce'),
        'n_train_samples':          int(sum(len(d) for d in task._train_datasets)),
    }, allow_val_change=True)

    global_epoch    = 0
    global_step     = 0
    saved_codebooks = None
    # task_acc_matrix[i][j] = acc on task j's OWN classes, evaluated at END of task i
    task_acc_matrix: List[List[float]] = []
    # best_acc_per_task[j] = max acc on task j's OWN classes across ALL evaluation points
    best_acc_per_task: Dict[int, float] = {}
    per_task_acc_history: Dict[int, List[float]] = {}

    # toy_imbalanced tracking
    best_non_dom_acc = 0.0
    non_dom_acc_history: List[float] = []
    dom_acc_history: List[float] = []
    best_non_dom_mean10 = 0.0          # best rolling 10-epoch mean (smoothed peak)
    dom_set = set(task._dominant_indices) if cfg.benchmark == 'toy_imbalanced' else set()
    eval_seed = cfg.seed + 99999       # fixed seed for deterministic eval

    # ── outer loop ────────────────────────────────────────────────────────────
    for i_iter in range(task.n_chunks):

        trainloader = task.set_level(i_iter, batch_size=cfg.batch_size)
        n_batches   = len(trainloader)
        pbar        = tqdm(range(cfg.n_epochs), leave=True)

        optimizer   = get_optimizer(model, cfg, saved_codebooks=saved_codebooks, task_id=i_iter)
        if cfg.optimizer == 'fogo' and hasattr(optimizer, 'set_task'):
            optimizer.set_task(i_iter)
        target_lr   = [pg['lr'] for pg in optimizer.param_groups]
        warmup_rate = 0.1

        # drift strategy needs a centroid snapshot at task start
        if cfg.optimizer == 'fogo' and hasattr(optimizer, 'begin_task_snapshot'):
            optimizer.begin_task_snapshot()

        if i_iter == 0:
            wandb.config.update(optimizer_hparams(optimizer, cfg),
                                allow_val_change=True)

        # reinit interventions
        if i_iter > 0:
            if cfg.snp['coef'] > 0:
                shrink_and_perturb(model, init_model, cfg.snp['coef'])
            if cfg.full_reset['enable']:
                for (n1,p1),(n2,p2) in zip(model.named_parameters(),
                                            init_model.named_parameters()):
                    assert n1==n2; p1.data = p2.data.clone()
                for (n1,b1),(n2,b2) in zip(model.named_buffers(),
                                            init_model.named_buffers()):
                    assert n1==n2; b1.data = b2.data.clone()
            if cfg.dash['alpha'] > 0 or cfg.dash['lambda'] > 0:
                dash(model, cfg.dash['alpha'], cfg.dash['lambda'],
                     deepcopy(trainloader), criterion, device)
            if cfg.fire['enable']:
                fire(model, iteration=cfg.fire['iter_num'],
                     is_vit=(cfg.model == "TinyViT"))

        # ── epoch loop ────────────────────────────────────────────────────────
        local_step   = 0
        task_start_t = time.monotonic()

        for epoch in pbar:
            pbar.set_description(
                f"[{cfg.optimizer}] Task {i_iter+1}/{task.n_chunks}  "
                f"Epoch {epoch+1}/{cfg.n_epochs}")

            epoch_start_t = time.monotonic()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)

            # lr warmup (resets each task)
            we = max(1, int(cfg.n_epochs * warmup_rate))

            if cfg.n_epochs <= 1:
                lr_mult = 1.0
            elif epoch < we:
                lr_mult = float(epoch + 1) / float(we)
            else:
                lr_mult = 1.0

            for pg, t_lr in zip(optimizer.param_groups, target_lr):
                pg["lr"] = t_lr * lr_mult

            total = correct = 0
            epoch_loss     = 0.0
            epoch_fogo_log = None
            grad_norms     = []
            # dom/ndom train-time tracking
            dom_correct = dom_total = 0
            ndom_correct = ndom_total = 0
            dom_loss_sum = ndom_loss_sum = 0.0

            for inputs, labels, orig_idx, _ in trainloader:
                model.train()
                inputs, labels = inputs.to(device), labels.to(device)

                outputs   = model(inputs)
                _, pred   = outputs.max(1)
                total    += labels.size(0)
                correct  += pred.eq(labels).sum().item()
                loss      = criterion(outputs, labels)
                epoch_loss += loss.item()

                # ── per-sample dom/ndom split ─────────────────────────────
                if cfg.benchmark == 'toy_imbalanced':
                    dom_mask = torch.tensor(
                        [int(idx.item()) in dom_set for idx in orig_idx],
                        dtype=torch.bool, device=device)
                    ndom_mask = ~dom_mask
                    if dom_mask.any():
                        dom_correct += pred[dom_mask].eq(labels[dom_mask]).sum().item()
                        dom_total   += dom_mask.sum().item()
                        with torch.no_grad():
                            dom_loss_sum += criterion(outputs[dom_mask], labels[dom_mask]).item() * dom_mask.sum().item()
                    if ndom_mask.any():
                        ndom_correct += pred[ndom_mask].eq(labels[ndom_mask]).sum().item()
                        ndom_total   += ndom_mask.sum().item()
                        with torch.no_grad():
                            ndom_loss_sum += criterion(outputs[ndom_mask], labels[ndom_mask]).item() * ndom_mask.sum().item()

                if cfg.regen['coef'] > 0:
                    reg = sum(((p-p0.data)**2).sum()
                              for (_,p),(_,p0) in zip(
                                  model.named_parameters(),
                                  init_model.named_parameters()))
                    loss = loss + cfg.regen['coef'] / 2.0 * reg

                if cfg.parseval_reg['enable']:
                    loss = loss + parseval_loss(model,scale=1)*cfg.parseval_reg['coef']

                # ── EWC / ER / DER++ ──────────────────────────────────────
                if cfg.ewc['enable'] and i_iter > 0:
                    loss = loss + ewc_handle.penalty()

                if cfg.er['enable'] and i_iter > 0:
                    loss = loss + er_handle.replay_loss(model, device, criterion)

                if cfg.der_plus_plus['enable'] and i_iter > 0:
                    loss = loss + der_handle.replay_loss(model, device)

                # observe — before backward so outputs graph is still alive
                if cfg.er['enable']:
                    er_handle.observe(inputs, labels)
                if cfg.der_plus_plus['enable']:
                    der_handle.observe(inputs, labels, outputs)

                # ── backward ──────────────────────────────────────────────
                optimizer.zero_grad()
                loss.backward()

                gn = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    cfg.clip_grad_norm if cfg.clip_grad_norm > 0 else float('inf')
                ).item()
                grad_norms.append(gn)

                sl = optimizer.step()
                if sl is not None:
                    epoch_fogo_log = sl

                if cfg.cbp['enable']:
                    cbp_handle.apply(trainloader)
                if cfg.snr['enable']:
                    snr_handle.apply(trainloader, optimizer)

            train_acc   = correct / total
            epoch_time  = time.monotonic() - epoch_start_t
            peak_mem_mb = (torch.cuda.max_memory_allocated(device)/1024**2
                           if device.type == 'cuda' else 0.0)

            pbar.set_postfix(
                loss=f"{epoch_loss/n_batches:.3f}",
                lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                gn=f"{float(np.mean(grad_norms)):.2f}",
            )

            # ── per-epoch log ─────────────────────────────────────────────────
            if global_epoch % cfg.log_every == 0:
                global_step += 1

                # test_acc_task: current task's OWN classes only
                test_acc_task = task.test_task(model, device)
                # test_acc_full: all seen classes so far (cumulative up to i_iter)
                test_acc_full = task.test(model, device, full=False)

                log: Dict = {
                    'train/acc':        train_acc,
                    'train/loss':       epoch_loss / max(n_batches, 1),
                    'test/acc_task':    test_acc_task,   # current task's OWN classes only
                    'test/acc_full':    test_acc_full,   # all seen classes so far
                    'task':             i_iter,
                    'epoch_in_task':    epoch,
                    'global_epoch':     global_epoch,
                    'global_step':      global_step,
                    'grad/norm_mean':   float(np.mean(grad_norms)),
                    'grad/norm_max':    float(np.max(grad_norms)),
                    'eff/epoch_time_s': epoch_time,
                    'eff/steps_per_s':  n_batches / max(epoch_time, 1e-6),
                    'eff/peak_mem_mb':  peak_mem_mb,
                }

                # ── per-task forgetting curves (class_incremental only) ────────
                # Use test_task() so each curve tracks that task's OWN classes.
                # test/acc_curve/t{j}: acc on task j's own classes → true forgetting curve
                # test/forgetting_live/t{j}: best_ever[j] - current[j]
                if cfg.benchmark == 'class_incremental':
                    for j in range(i_iter):   # tasks already learned
                        task.level = j
                        # test_task() gives the accuracy on task j's own classes
                        acc_j = task.test_task(model, device)
                        log[f'test/acc_curve/t{j}'] = acc_j
                        if j not in best_acc_per_task or acc_j > best_acc_per_task[j]:
                            best_acc_per_task[j] = acc_j
                        log[f'test/forgetting_live/t{j}'] = best_acc_per_task[j] - acc_j
                        per_task_acc_history.setdefault(j, []).append(acc_j)
                    task.level = i_iter   # restore

                # ── toy_imbalanced: dominant / non-dominant tracking ───────
                if cfg.benchmark == 'toy_imbalanced':
                    # train-time split (from batch loop)
                    train_acc_dom  = dom_correct / max(dom_total, 1)
                    train_acc_ndom = ndom_correct / max(ndom_total, 1)
                    log['train/acc_dominant']      = train_acc_dom
                    log['train/acc_non_dominant']   = train_acc_ndom
                    log['train/acc_gap']            = train_acc_dom - train_acc_ndom
                    log['train/loss_dominant']      = dom_loss_sum / max(dom_total, 1)
                    log['train/loss_non_dominant']  = ndom_loss_sum / max(ndom_total, 1)
                    log['train/loss_gap']           = (dom_loss_sum / max(dom_total, 1)) - (ndom_loss_sum / max(ndom_total, 1))
                    log['train/n_dominant']         = dom_total
                    log['train/n_non_dominant']     = ndom_total

                    # deterministic eval (fix seed → same BN/dropout state)
                    torch.manual_seed(eval_seed)
                    if device.type == 'cuda':
                        torch.cuda.manual_seed(eval_seed)

                    acc_dom     = task.test_dominant(model, device)
                    acc_non_dom = task.test_non_dominant(model, device)
                    log['eval/acc_dominant']     = acc_dom
                    log['eval/acc_non_dominant'] = acc_non_dom
                    log['eval/acc_gap']          = acc_dom - acc_non_dom

                    # ── long_tail: Many / Medium / Few on balanced test ────
                    if is_long_tail:
                        g = task.test_groups(model, device)
                        log['eval/lt_many']     = g['many']
                        log['eval/lt_medium']   = g['medium']
                        log['eval/lt_few']      = g['few']
                        log['eval/lt_overall']  = g['overall']
                        if g['few'] >= 0 and g['many'] >= 0:
                            log['eval/lt_head_tail_gap'] = g['many'] - g['few']

                    # restore training seed
                    torch.manual_seed(cfg.seed + global_epoch)
                    if device.type == 'cuda':
                        torch.cuda.manual_seed(cfg.seed + global_epoch)

                    # track history
                    non_dom_acc_history.append(acc_non_dom)
                    dom_acc_history.append(acc_dom)

                    # raw forgetting (kept for backward compat)
                    if acc_non_dom > best_non_dom_acc:
                        best_non_dom_acc = acc_non_dom
                    log['eval/forgetting_raw'] = best_non_dom_acc - acc_non_dom

                    # ── smoothed forgetting (rolling 10-epoch mean) ────────
                    W = 10
                    n_hist = len(non_dom_acc_history)
                    if n_hist >= W:
                        cur_mean10 = float(np.mean(non_dom_acc_history[-W:]))
                        cur_std10  = float(np.std(non_dom_acc_history[-W:]))
                        dom_mean10 = float(np.mean(dom_acc_history[-W:]))
                        if cur_mean10 > best_non_dom_mean10:
                            best_non_dom_mean10 = cur_mean10
                        log['eval/acc_non_dom_mean10']      = cur_mean10
                        log['eval/acc_non_dom_std10']        = cur_std10
                        log['eval/acc_dom_mean10']            = dom_mean10
                        log['eval/gap_mean10']                = dom_mean10 - cur_mean10
                        log['eval/forgetting_non_dominant']   = best_non_dom_mean10 - cur_mean10
                    else:
                        # not enough history yet — use raw
                        log['eval/forgetting_non_dominant'] = best_non_dom_acc - acc_non_dom

                # current task's own acc curve + update best
                log[f'test/acc_curve/t{i_iter}'] = test_acc_task
                if i_iter not in best_acc_per_task or test_acc_task > best_acc_per_task[i_iter]:
                    best_acc_per_task[i_iter] = test_acc_task

                # lr per param group
                for k, pg in enumerate(optimizer.param_groups):
                    log[f'lr/group_{k}'] = pg['lr']
                # weight norms
                log.update(log_weight_norms(model))
                # FOGO metrics
                if epoch_fogo_log is not None:
                    for k, v in epoch_fogo_log.items():
                        if isinstance(v, np.ndarray):
                            log[k] = wandb.Histogram(v)
                        elif isinstance(v, (int, float)):
                            log[k] = v

                wandb.log(log, step=global_step)
                postfix = {
                    'loss': f"{epoch_loss/n_batches:.3f}",
                    'lr':   f"{optimizer.param_groups[0]['lr']:.1e}",
                    'tr':   f"{train_acc:.3f}",
                    'test': f"{test_acc_full:.3f}",
                }
                if cfg.benchmark == 'toy_imbalanced':
                    postfix['tr_d']  = f"{log['train/acc_dominant']:.3f}"
                    postfix['tr_nd'] = f"{log['train/acc_non_dominant']:.3f}"
                    postfix['ev_d']  = f"{log['eval/acc_dominant']:.3f}"
                    postfix['ev_nd'] = f"{log['eval/acc_non_dominant']:.3f}"
                    postfix['fgt']   = f"{log['eval/forgetting_non_dominant']:.3f}"
                pbar.set_postfix(postfix)

            if cfg.redo['enable']:
                redo_handle.apply(trainloader, optimizer)

            local_step   += 1
            global_epoch += 1

        # ── CL end-of-task hooks ──────────────────────────────────────────────
        if cfg.ewc['enable']:
            fisher_loader = task.set_level(i_iter, batch_size=cfg.batch_size)
            ewc_handle.update(fisher_loader, device,
                              n_samples=cfg.ewc['n_samples'])

        # ── end-of-task evaluation ────────────────────────────────────────────
        # Build task_acc_matrix row i: acc on each task j's OWN classes.
        # test_task() so that row[j] is task j's isolated accuracy,
        # not the cumulative accuracy on all seen classes up to j.
        task_time = time.monotonic() - task_start_t

        row: List[float] = []
        for j in range(i_iter + 1):
            task.level = j
            # test_task() gives the accuracy on task j's own classes only
            acc_j = task.test_task(model, device)
            row.append(acc_j)
            if j not in best_acc_per_task or acc_j > best_acc_per_task[j]:
                best_acc_per_task[j] = acc_j
        task.level = i_iter   # restore

        for j, acc_j in enumerate(row):
            per_task_acc_history.setdefault(j, []).append(acc_j)

        task_acc_matrix.append(row)

        # acc_full: cumulative seen classes (test(full=False) at current level)
        acc_full_cumulative = task.test(model, device, full=False)

        task_log: Dict = {
            f'task_summary/task_{i_iter}/acc_task': row[i_iter],       # own classes
            f'task_summary/task_{i_iter}/acc_full': acc_full_cumulative,  # cumulative seen
            f'task_summary/task_{i_iter}/time_s':   task_time,
        }
        for j, acc_j in enumerate(row):
            task_log[f'task_summary/task_{i_iter}/acc_on_t{j}'] = acc_j

        # per-task forgetting using test_task-based best_ever
        if cfg.benchmark == 'class_incremental':
            for j in range(i_iter):
                best_j   = best_acc_per_task.get(j, task_acc_matrix[j][j])
                current  = row[j]
                task_log[f'task_summary/task_{i_iter}/forgetting_t{j}'] = best_j - current
                task_log[f'task_summary/task_{i_iter}/best_ever_t{j}']  = best_j

        if cfg.benchmark == 'class_incremental' and i_iter >= 1:
            task_log.update(compute_cl_metrics(task_acc_matrix, best_acc_per_task))
            # avg_acc_so_far = mean of per-task accuracies (correct CL definition)
            task_log['cl/avg_acc_seen'] = float(np.mean(row))
            task_log['cl/avg_acc_so_far'] = float(np.mean(row))  # optional backward-compatible alias

        wandb.log(task_log, step=global_step)

        forget_str = ""
        if cfg.benchmark == 'class_incremental' and i_iter >= 1:
            f_val = task_log.get('cl/forgetting', 0)
            b_val = task_log.get('cl/bwt', 0)
            a_val = task_log.get('cl/avg_acc_so_far', float(np.mean(row)))
            forget_str = f"  avg={a_val:.3f}  forget={f_val:.3f}  BWT={b_val:.3f}"

        print(f"\n{'─'*60}")
        print(f"  Task {i_iter+1}/{task.n_chunks} done  |  {task_time:.1f}s")
        print(f"  per-task acc (own classes): " + "  ".join(f"T{j}={a:.3f}" for j, a in enumerate(row)))
        print(f"  acc_full (seen classes)={acc_full_cumulative:.3f}  avg_acc={float(np.mean(row)):.3f}{forget_str}")
        print(f"{'─'*60}")

        if cfg.optimizer == 'fogo':
            optimizer.freeze_current_codebooks()   # compress + freeze active CBs
            saved_codebooks = optimizer.codebook_state_dict()

        del trainloader
        torch.cuda.empty_cache()
        gc.collect()

    # ── final summary ─────────────────────────────────────────────────────────
    if cfg.benchmark == 'class_incremental' and len(task_acc_matrix) >= 2:
        final = compute_cl_metrics(task_acc_matrix, best_acc_per_task)
        final['final/acc_full'] = task.test(model, device, full=True)  # all classes

        for j in range(len(task_acc_matrix) - 1):
            best_j   = best_acc_per_task.get(j, task_acc_matrix[j][j])
            current  = task_acc_matrix[-1][j]
            final[f'final/forgetting_t{j}'] = best_j - current
            final[f'final/acc_t{j}']        = current
            final[f'final/best_ever_t{j}']  = best_j

        wandb.log(final, step=global_step)
        print(f"\n{'═'*60}")
        print(f"  FINAL RESULTS  ({cfg.task} / {cfg.model} / {cfg.optimizer})")
        print(f"  avg_acc={final['cl/avg_acc']:.3f}  "
              f"forgetting={final['cl/forgetting']:.3f}  "
              f"BWT={final['cl/bwt']:.3f}  "
              f"intransigence={final['cl/intransigence']:.3f}")
        print(f"  per-task final acc (own classes):")
        for j in range(len(task_acc_matrix) - 1):
            best_j  = final.get(f'final/best_ever_t{j}', 0)
            curr_j  = final.get(f'final/acc_t{j}', 0)
            forg_j  = final.get(f'final/forgetting_t{j}', 0)
            print(f"    T{j}: best={best_j:.3f}  final={curr_j:.3f}  forgetting={forg_j:.3f}")
        print(f"{'═'*60}\n")

    # ── toy_imbalanced final summary ──────────────────────────────────────────
    if cfg.benchmark == 'toy_imbalanced' and len(non_dom_acc_history) > 0:
        torch.manual_seed(eval_seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed(eval_seed)

        final_dom     = task.test_dominant(model, device)
        final_non_dom = task.test_non_dominant(model, device)
        final_test    = task.test(model, device, full=True)

        W = 10
        n_hist = len(non_dom_acc_history)
        if n_hist >= W:
            ndom_mean10 = float(np.mean(non_dom_acc_history[-W:]))
            ndom_std10  = float(np.std(non_dom_acc_history[-W:]))
            dom_mean10  = float(np.mean(dom_acc_history[-W:]))
        else:
            ndom_mean10 = float(np.mean(non_dom_acc_history))
            ndom_std10  = float(np.std(non_dom_acc_history)) if n_hist > 1 else 0.0
            dom_mean10  = float(np.mean(dom_acc_history)) if dom_acc_history else final_dom

        forgetting_smooth = best_non_dom_mean10 - ndom_mean10
        forgetting_raw    = best_non_dom_acc - final_non_dom

        final = {
            'final/acc_test':               final_test,
            'final/acc_dominant':            final_dom,
            'final/acc_non_dominant':        final_non_dom,
            'final/acc_gap':                 final_dom - final_non_dom,
            'final/acc_non_dom_mean10':      ndom_mean10,
            'final/acc_non_dom_std10':       ndom_std10,
            'final/acc_dom_mean10':          dom_mean10,
            'final/gap_mean10':             dom_mean10 - ndom_mean10,
            'final/best_non_dom_mean10':    best_non_dom_mean10,
            'final/forgetting_smooth':      forgetting_smooth,
            'final/forgetting_raw':         forgetting_raw,
        }
        if is_long_tail:
            g = task.test_groups(model, device)
            final['final/lt_many']    = g['many']
            final['final/lt_medium']  = g['medium']
            final['final/lt_few']     = g['few']
            final['final/lt_overall'] = g['overall']
            if g['few'] >= 0 and g['many'] >= 0:
                final['final/lt_head_tail_gap'] = g['many'] - g['few']
            per_cls = task.per_class_accuracy(model, device)
            final['final/lt_per_class_acc'] = wandb.Histogram(per_cls)
            np.save(f"per_class_acc_{cfg.optimizer}_seed{cfg.seed}.npy", per_cls)

        wandb.log(final, step=global_step)

        if is_long_tail:
            print(f"\n{'═'*60}")
            print(f"  LONG-TAIL RESULTS  ({cfg.task} / {cfg.model} / {cfg.optimizer})")
            print(f"  IF={imbalance_factor}  type={imbalance_type}  "
                  f"loss={getattr(cfg, 'loss_type', 'ce')}  seed={cfg.seed}")
            print(f"  overall={g['overall']:.4f}")
            print(f"  many={g['many']:.4f}  medium={g['medium']:.4f}  few={g['few']:.4f}")
            if g['few'] >= 0 and g['many'] >= 0:
                print(f"  head-tail gap={g['many'] - g['few']:.4f}")
            print(f"{'═'*60}")

        print(f"\n{'═'*60}")
        print(f"  TOY IMBALANCED RESULTS  ({cfg.task} / {cfg.model} / {cfg.optimizer})")
        print(f"  test_acc={final_test:.3f}")
        print(f"  dominant:  last={final_dom:.3f}  mean10={dom_mean10:.3f}")
        print(f"  non_dom:   last={final_non_dom:.3f}  mean10={ndom_mean10:.3f}  std10={ndom_std10:.3f}")
        print(f"  gap:       last={final_dom - final_non_dom:.3f}  mean10={dom_mean10 - ndom_mean10:.3f}")
        print(f"  forgetting: smooth={forgetting_smooth:.3f}  raw={forgetting_raw:.3f}")
        print(f"{'═'*60}\n")

    wandb.finish()


if __name__ == "__main__":
    import argparse
    from config import get_config

    runtime_parser = argparse.ArgumentParser(add_help=False)
    runtime_parser.add_argument('-GPU', '--GPU', action='store_true', default=False)
    runtime_parser.add_argument('--device', type=str, default=None)
    runtime_args, remaining_argv = runtime_parser.parse_known_args(sys.argv[1:])
    sys.argv = [sys.argv[0]] + remaining_argv

    cfg = get_config()
    cfg.GPU = runtime_args.GPU
    if runtime_args.device is not None:
        cfg.device = runtime_args.device
    elif not hasattr(cfg, 'device'):
        cfg.device = None

    main(cfg)