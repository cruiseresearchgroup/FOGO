"""
train.py — three benchmarks: normal | class_incremental | domain_incremental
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

from models import get_resnet18_CIFAR10, get_TinyViT_CIFAR100, get_VGG16_TinyImageNet, get_resnet18_PACS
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
from fogo_config import get_fogo_config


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
                 'TinyImageNet': (1,3,64,64), 'PACS': (1,3,224,224)}[cfg.task]
        s = summary(model, input_size=shape, verbose=0, device=device, col_names=())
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
                out['optim/adam_lr'] = pg['lr']

    return out


def compute_cl_metrics(
    task_acc_matrix:   List[List[float]],
    best_acc_per_task: Dict[int, float],
) -> Dict[str, float]:
    n = len(task_acc_matrix)
    if n < 2:
        return {}

    last    = task_acc_matrix[-1]
    avg_acc = float(np.mean(last[:n]))

    forget_list = []
    bwt_list    = []
    for j in range(n - 1):
        acc_now          = last[j] if j < len(last) else 0.0
        best_ever        = best_acc_per_task.get(j, task_acc_matrix[j][j])
        acc_when_learned = task_acc_matrix[j][j]
        forget_list.append(best_ever - acc_now)
        bwt_list.append(acc_now - acc_when_learned)

    intransigence = 1.0 - last[-1] if last else 0.0

    return {
        'cl/avg_acc':       avg_acc,
        'cl/forgetting':    float(np.mean(forget_list)) if forget_list else 0.0,
        'cl/bwt':           float(np.mean(bwt_list))    if bwt_list    else 0.0,
        'cl/intransigence': intransigence,
        'cl/n_tasks_done':  float(n),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Optimizer / model factories
# ══════════════════════════════════════════════════════════════════════════════

def get_optimizer(model, cfg, saved_codebooks=None, task_id=0):
    if cfg.optimizer == 'fogo':
        c = cfg.fogo if hasattr(cfg, 'fogo') else {}
        return get_fogo_optimizer(
            model,
            model_type          = cfg.model,
            lr                  = cfg.lr,
            codebook_state_dict = saved_codebooks,
            task_id             = task_id,
            # ── codebook capacity ──────────────────────────────────────────
            codebook_size        = c.get('codebook_size',       64),
            proj_dim             = c.get('proj_dim',            128),
            K_frz                = c.get('K_frz',               32),
            head_codebook_size   = c.get('head_codebook_size',  32),
            head_proj_dim        = c.get('head_proj_dim',       64),
            head_K_frz           = c.get('head_K_frz',          16),
            # ── stream blending ───────────────────────────────────────────
            momentum             = c.get('momentum',            0.95),
            momentum_fast        = c.get('momentum_fast',       0.35),
            ns_steps_slow        = c.get('ns_steps_slow',       5),
            ns_steps_fast        = c.get('ns_steps_fast',       5),
            beta_ema             = c.get('beta_ema',            0.97),
            xi                   = c.get('xi',                  0.4),
            # ── short-term filter ─────────────────────────────────────────
            epsilon_st           = c.get('epsilon_st',          0.25),
            gamma_hi             = c.get('gamma_hi',            0.02),
            gamma_st_min         = c.get('gamma_st_min',        0.2),
            gamma_st_max         = c.get('gamma_st_max',        0.7),
            lambda_hi            = c.get('lambda_hi',           0.1),
            beta_r               = c.get('beta_r',              0.95),
            kappa                = c.get('kappa',               0.15),
            tau_plus             = c.get('tau_plus',            1.0),
            tau_minus            = c.get('tau_minus',           1.0),
            # ── long-term protection ──────────────────────────────────────
            epsilon_lt           = c.get('epsilon_lt',          0.05),
            gamma_lt             = c.get('gamma_lt',            1.5),
            head_gamma_lt        = c.get('head_gamma_lt',       1.5),
            # ── codebook learning ─────────────────────────────────────────
            lambda_c             = c.get('lambda_c',            0.05),
            top_r                = c.get('top_r',               12),
            lambda_prox          = c.get('lambda_prox',         1.0),
            reset_threshold      = c.get('reset_threshold',     0.10),
            reset_every          = c.get('reset_every',         50),
            update_scale         = c.get('update_scale',        0.1),
            head_update_scale    = c.get('head_update_scale',   0.1),
            log_every            = c.get('log_every',           100),
            # ── compress strategy ─────────────────────────────────────────
            cb_compress_strategy = c.get('cb_compress_strategy', 'hybrid'),
            cb_usage_weight      = c.get('cb_usage_weight',      1.0),
            cb_uniqueness_weight = c.get('cb_uniqueness_weight', 1.0),
            cb_drift_weight      = c.get('cb_drift_weight',      1.0),
            # ── replay (disabled by default) ──────────────────────────────
            replay_enable        = c.get('replay_enable',        False),
            replay_batch_size    = c.get('replay_batch_size',    16),
            replay_strength      = c.get('replay_strength',      0.0),
            replay_rho           = c.get('replay_rho',           5.0),
            replay_trigger_only  = c.get('replay_trigger_only',  False),
            replay_min_cos       = c.get('replay_min_cos',       0.0),
            head_replay_strength = c.get('head_replay_strength', 0.0),
            # ── stage freeze quotas (overridable per order) ───────────
            stage_freeze_quotas  = c.get('stage_freeze_quotas', None),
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
        elif cfg.model in ('VGG16', 'RESNET18_PACS'):
            muon_p = [p for p in model.backbone.parameters()
                      if p.ndim >= 2 and p.requires_grad]
            adam_p = ([p for p in model.backbone.parameters()
                       if p.ndim < 2 and p.requires_grad]
                      + list(model.head.parameters()))
        else:
            raise NotImplementedError(f"Muon not configured for {cfg.model}")
        return SingleDeviceMuonWithAuxAdam([
            dict(params=muon_p, use_muon=True,  lr=cfg.lr / 0.1),
            dict(params=adam_p, use_muon=False, lr=cfg.lr, betas=(0.9, 0.95)),
        ])

    return torch.optim.Adam(model.parameters(), lr=cfg.lr)


def build_model(cfg):
    if cfg.model == 'RESNET18':
        assert cfg.task == 'CIFAR10';       return get_resnet18_CIFAR10()
    if cfg.model == 'TinyViT':
        assert cfg.task == 'CIFAR100';      return get_TinyViT_CIFAR100()
    if cfg.model == 'VGG16':
        assert cfg.task == 'TinyImageNet';  return get_VGG16_TinyImageNet()
    if cfg.model == 'RESNET18_PACS':
        assert cfg.task == 'PACS';          return get_resnet18_PACS(
            pretrained=getattr(cfg, 'pretrained', True))
    raise ValueError(f"Unknown model: {cfg.model}")


# ══════════════════════════════════════════════════════════════════════════════
#  CLI / device helpers
# ══════════════════════════════════════════════════════════════════════════════

def _normalize_device_string(device_value):
    if device_value is None: return None
    device_str = str(device_value).strip()
    if device_str == "": return None
    low = device_str.lower()
    if low in {"auto", "none"}: return None
    if low.isdigit(): return f"cuda:{low}"
    if low == "gpu": return "cuda"
    return low


def resolve_device(cfg) -> torch.device:
    requested    = _normalize_device_string(getattr(cfg, 'device', None))
    use_gpu_flag = bool(getattr(cfg, 'GPU', False))
    if requested is None and use_gpu_flag: requested = 'cuda'
    if requested is None: requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():
        print(f"[Warning] Requested '{requested}' but CUDA unavailable. Falling back to CPU.")
        requested = 'cpu'
    return torch.device(requested)


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def _run_name(cfg) -> str:
    """Build wandb run name: {cl_method}_{optimizer} or just {optimizer}."""
    parts = []
    if cfg.ewc['enable']:            parts.append('ewc')
    if cfg.er['enable']:             parts.append('er')
    if cfg.der_plus_plus['enable']:  parts.append('derpp')
    if cfg.fire['enable']:           parts.append('fire')
    if cfg.cbp['enable']:            parts.append('cbp')
    parts.append(cfg.optimizer)
    return '_'.join(parts)


def main(cfg):
    cfg.print()
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = resolve_device(cfg)

    if cfg.task == 'PACS':
        task = TASKS[cfg.task](
            benchmark=cfg.benchmark, seed=cfg.seed,
            order_idx=int(getattr(cfg, 'order_idx', 0)),
            root=(getattr(cfg, 'pacs_root', '') or None),
        )
    else:
        task = TASKS[cfg.task](benchmark=cfg.benchmark, seed=cfg.seed)

    model      = build_model(cfg).to(device)
    init_model = deepcopy(model)
    criterion  = torch.nn.CrossEntropyLoss()

    is_incremental = cfg.benchmark in ('class_incremental', 'domain_incremental')

    # ── FOGO config: select profile based on domain order + CL method ────────
    if cfg.optimizer == 'fogo' and hasattr(task, '_task_schedule'):
        schedule = getattr(task, '_task_schedule', None)
        has_reg    = cfg.ewc['enable']
        has_replay = cfg.er['enable'] or cfg.der_plus_plus['enable']
        fogo_profile = get_fogo_config(schedule, has_reg=has_reg, has_replay=has_replay)
        cfg.fogo.update(fogo_profile)
        print(f"[FOGO-PACS] Profile params: " + ", ".join(
            f"{k}={v}" for k, v in sorted(cfg.fogo.items())
            if not isinstance(v, dict)))

        sketch = schedule and schedule[0] == 'sketch'
        suffix = '_with_replay' if has_replay else ('_with_reg' if has_reg else '')
        tag = ('sketch_first' if sketch else 'default') + suffix
        print(f"[FOGO-PACS] Loaded profile: {tag}")

    print(f"Device: {device}  |  Tasks: {task.n_chunks}  |  "
          f"Params: {count_params(model)['total']:,}")

    # ── intervention handles ──────────────────────────────────────────────────
    if cfg.redo['enable']:
        redo_handle = ReDO(model, period=cfg.redo['period'],
                           threshold=cfg.redo['threshold'])
    if cfg.cbp['enable']:
        cbp_handle = CBP(model, period=1,
                         replacement_rate=cfg.cbp['replacement_rate'],
                         maturity_threshold=cfg.cbp['maturity_threshold'],
                         device=device)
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
    if flops: print(f"  flops/forward={flops/1e9:.2f}G")
    print(f"{'─'*60}\n")

    wandb.init(
        project=f"{cfg.benchmark}_{cfg.task}_{cfg.model}",
        name=f"{_run_name(cfg)}_seed{cfg.seed}",
        config=cfg,
        mode="disabled" if cfg.disable_wandb else "online",
    )
    wandb.config.update({
        'model/params_total':       pc['total'],
        'model/params_trainable':   pc['trainable'],
        'model/params_backbone':    pc['backbone'],
        'model/params_head':        pc['head'],
        'model/flops_forward':      flops if flops else -1,
        'runtime/device_requested': getattr(cfg, 'device', None),
        'runtime/device_used':      str(device),
        'runtime/gpu_flag':         bool(getattr(cfg, 'GPU', False)),
        'n_tasks':                  task.n_chunks,
    }, allow_val_change=True)

    if is_incremental:
        wandb.define_metric("curve/*", step_metric="curve/global_epoch")

    global_epoch       = 0
    global_step        = 0
    saved_codebooks    = None
    task_acc_matrix:      List[List[float]]     = []
    best_acc_per_task:    Dict[int, float]       = {}   # best-ever on task j (any point)
    acc_when_learned:     Dict[int, float]       = {}   # best acc on task j DURING task j's own training
    per_task_acc_history: Dict[int, List[float]] = {}

    # ── outer loop ────────────────────────────────────────────────────────────
    for i_iter in range(task.n_chunks):

        trainloader = task.set_level(i_iter, batch_size=cfg.batch_size)
        n_batches   = len(trainloader)
        pbar        = tqdm(range(cfg.n_epochs), leave=True)

        optimizer = get_optimizer(model, cfg,
                                  saved_codebooks=saved_codebooks,
                                  task_id=i_iter)

        if cfg.optimizer == 'fogo' and hasattr(optimizer, 'set_task'):
            optimizer.set_task(i_iter)
        if cfg.optimizer == 'fogo' and hasattr(optimizer, 'begin_task_snapshot'):
            optimizer.begin_task_snapshot()

        target_lr   = [pg['lr'] for pg in optimizer.param_groups]
        warmup_rate = 0.1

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
                     is_vit=(cfg.model == "TinyViT"),
                     pretrained=getattr(cfg, 'pretrained', False))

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

            we      = max(1, int(cfg.n_epochs * warmup_rate))
            lr_mult = float(epoch + 1) / float(we) if epoch < we else 1.0
            for pg, t_lr in zip(optimizer.param_groups, target_lr):
                pg['lr'] = t_lr * lr_mult

            total = correct = 0
            epoch_loss     = 0.0
            epoch_fogo_log = None
            grad_norms     = []

            for inputs, labels, _, _ in trainloader:
                model.train()

                if is_incremental and i_iter > 0:
                    for m in model.modules():
                        if isinstance(m, (torch.nn.BatchNorm2d,
                                          torch.nn.BatchNorm1d,
                                          torch.nn.SyncBatchNorm)):
                            m.eval()

                inputs, labels = inputs.to(device), labels.to(device)
                outputs        = model(inputs)
                _, pred        = outputs.max(1)
                total         += labels.size(0)
                correct       += pred.eq(labels).sum().item()
                loss           = criterion(outputs, labels)
                epoch_loss    += loss.item()

                if cfg.regen['coef'] > 0:
                    reg = sum(((p-p0.data)**2).sum()
                              for (_,p),(_,p0) in zip(
                                  model.named_parameters(),
                                  init_model.named_parameters()))
                    loss = loss + cfg.regen['coef'] / 2.0 * reg

                if cfg.parseval_reg['enable']:
                    loss = loss + parseval_loss(model, scale=1) * cfg.parseval_reg['coef']

                # ── EWC / ER / DER++ ──────────────────────────────────────────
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

                # ── backward ──────────────────────────────────────────────────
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

                if cfg.cbp['enable']: cbp_handle.apply(trainloader)
                if cfg.snr['enable']: snr_handle.apply(trainloader, optimizer)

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

                test_acc_task = task.test_task(model, device)
                test_acc_full = task.test(model, device, full=False)

                log: Dict = {
                    'train/acc':        train_acc,
                    'train/loss':       epoch_loss / max(n_batches, 1),
                    'test/acc_task':    test_acc_task,
                    'test/acc_full':    test_acc_full,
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

                if is_incremental:
                    for j in range(i_iter):
                        task.level = j
                        acc_j = task.test_task(model, device)
                        log[f'test/acc_curve/t{j}'] = acc_j
                        if j not in best_acc_per_task or acc_j > best_acc_per_task[j]:
                            best_acc_per_task[j] = acc_j
                        log[f'test/forgetting_live/t{j}'] = best_acc_per_task[j] - acc_j
                        per_task_acc_history.setdefault(j, []).append(acc_j)
                    task.level = i_iter

                log[f'test/acc_curve/t{i_iter}'] = test_acc_task
                if i_iter not in best_acc_per_task or test_acc_task > best_acc_per_task[i_iter]:
                    best_acc_per_task[i_iter] = test_acc_task

                for k, pg in enumerate(optimizer.param_groups):
                    log[f'lr/group_{k}'] = pg['lr']
                log.update(log_weight_norms(model))

                if epoch_fogo_log is not None:
                    for k, v in epoch_fogo_log.items():
                        if isinstance(v, np.ndarray):
                            log[k] = wandb.Histogram(v)
                        elif isinstance(v, (int, float)):
                            log[k] = v

                wandb.log(log, step=global_step)
                pbar.set_postfix(
                    loss=f"{epoch_loss/n_batches:.3f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                    tr=f"{train_acc:.3f}",
                    task=f"{test_acc_task:.3f}",
                    full=f"{test_acc_full:.3f}",
                )

            if cfg.redo['enable']:
                redo_handle.apply(trainloader, optimizer)

            # ── curve eval every N epochs ─────────────────────────────────────
            eval_every = int(getattr(cfg, 'eval_curve_every', 3))
            if is_incremental and (epoch + 1) % eval_every == 0:
                n_seen = i_iter + 1
                accs = []
                for j in range(n_seen):
                    task.level = j
                    accs.append(task.test_task(model, device))
                task.level = i_iter

                # update best for current task only
                if accs[i_iter] > best_acc_per_task.get(i_iter, 0.0):
                    best_acc_per_task[i_iter] = accs[i_iter]

                # avg_acc = mean over all seen tasks (1 task → /1, 2 → /2, etc.)
                avg_acc = float(np.mean(accs))

                # avg_forgetting = mean(ref_j - acc_j) for previous tasks only
                # ref_j = acc_when_learned[j] (best during task j's own training)
                # 0 previous tasks → 0.0
                forg = []
                for j in range(i_iter):
                    ref = acc_when_learned.get(j, best_acc_per_task.get(j, 0.0))
                    forg.append(ref - accs[j])
                avg_forgetting = float(np.mean(forg)) if forg else 0.0

                wandb.log({
                    'curve/global_epoch':    float(global_epoch),
                    'curve/avg_acc':         avg_acc,
                    'curve/avg_forgetting':  avg_forgetting,
                })

            local_step   += 1
            global_epoch += 1

        # ── CL end-of-task hook ───────────────────────────────────────────────
        if cfg.ewc['enable']:
            fisher_loader = task.set_level(i_iter, batch_size=cfg.batch_size)
            ewc_handle.update(fisher_loader, device,
                              n_samples=cfg.ewc['n_samples'])

        # ── end-of-task evaluation ────────────────────────────────────────────
        task_time = time.monotonic() - task_start_t

        row: List[float] = []
        for j in range(i_iter + 1):
            task.level = j
            acc_j = task.test_task(model, device)
            row.append(acc_j)
            if j not in best_acc_per_task or acc_j > best_acc_per_task[j]:
                best_acc_per_task[j] = acc_j
        task.level = i_iter

        for j, acc_j in enumerate(row):
            per_task_acc_history.setdefault(j, []).append(acc_j)

        # Freeze best accuracy achieved on i_iter's own task — used as
        # the forgetting reference for all future evals.
        acc_when_learned[i_iter] = best_acc_per_task.get(i_iter, row[i_iter])

        task_acc_matrix.append(row)
        acc_full_cumulative = task.test(model, device, full=False)

        task_log: Dict = {
            f'task_summary/task_{i_iter}/acc_task': row[i_iter],
            f'task_summary/task_{i_iter}/acc_full': acc_full_cumulative,
            f'task_summary/task_{i_iter}/time_s':   task_time,
        }
        for j, acc_j in enumerate(row):
            task_log[f'task_summary/task_{i_iter}/acc_on_t{j}'] = acc_j

        if is_incremental:
            for j in range(i_iter):
                best_j = best_acc_per_task.get(j, task_acc_matrix[j][j])
                curr_j = row[j]
                task_log[f'task_summary/task_{i_iter}/forgetting_t{j}'] = best_j - curr_j
                task_log[f'task_summary/task_{i_iter}/best_ever_t{j}']  = best_j

        if is_incremental and i_iter >= 1:
            cl = compute_cl_metrics(task_acc_matrix, best_acc_per_task)
            task_log.update(cl)
            task_log['cl/avg_acc_so_far'] = cl['cl/avg_acc']

        # Increment step to avoid duplicate-step conflict with the last per-epoch log.
        global_step += 1
        wandb.log(task_log, step=global_step)

        forget_str = ""
        if is_incremental and i_iter >= 1:
            f_val = task_log.get('cl/forgetting', 0.0)
            b_val = task_log.get('cl/bwt', 0.0)
            a_val = task_log.get('cl/avg_acc', float(np.mean(row)))
            forget_str = f"  avg={a_val:.3f}  forget={f_val:.3f}  BWT={b_val:.3f}"

        unit = 'domain' if cfg.benchmark == 'domain_incremental' else 'classes'
        print(f"\n{'─'*60}")
        print(f"  Task {i_iter+1}/{task.n_chunks} done  |  {task_time:.1f}s")
        print(f"  per-task acc (own {unit}): " +
              "  ".join(f"T{j}={a:.3f}" for j, a in enumerate(row)))
        print(f"  acc_full={acc_full_cumulative:.3f}  "
              f"avg_acc={float(np.mean(row)):.3f}{forget_str}")
        print(f"{'─'*60}")

        if cfg.optimizer == 'fogo':
            optimizer.freeze_current_codebooks()
            saved_codebooks = optimizer.codebook_state_dict()

        del trainloader
        torch.cuda.empty_cache()
        gc.collect()

    # ── final summary ─────────────────────────────────────────────────────────
    if is_incremental and len(task_acc_matrix) >= 2:
        final = compute_cl_metrics(task_acc_matrix, best_acc_per_task)
        final['final/acc_full'] = task.test(model, device, full=True)

        n    = len(task_acc_matrix)
        last = task_acc_matrix[-1]
        for j in range(n - 1):
            best_j = best_acc_per_task.get(j, task_acc_matrix[j][j])
            curr_j = last[j]
            final[f'final/forgetting_t{j}'] = best_j - curr_j
            final[f'final/acc_t{j}']        = curr_j
            final[f'final/best_ever_t{j}']  = best_j
        final[f'final/acc_t{n-1}'] = last[n-1]

        wandb.log(final, step=global_step)

        unit = 'domain' if cfg.benchmark == 'domain_incremental' else 'classes'
        print(f"\n{'═'*60}")
        print(f"  FINAL RESULTS  ({cfg.task} / {cfg.model} / {cfg.optimizer})")
        print(f"  avg_acc={final['cl/avg_acc']:.3f}  "
              f"forgetting={final['cl/forgetting']:.3f}  "
              f"BWT={final['cl/bwt']:.3f}  "
              f"intransigence={final['cl/intransigence']:.3f}")
        print(f"  per-task final acc (own {unit}):")
        for j in range(n - 1):
            best_j = final.get(f'final/best_ever_t{j}', 0)
            curr_j = final.get(f'final/acc_t{j}', 0)
            forg_j = final.get(f'final/forgetting_t{j}', 0)
            print(f"    T{j}: best={best_j:.3f}  final={curr_j:.3f}  forgetting={forg_j:.3f}")
        print(f"    T{n-1}: final={last[n-1]:.3f}  (current task — no forgetting)")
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