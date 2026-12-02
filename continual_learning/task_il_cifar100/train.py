"""
train.py — two benchmarks: normal | class_incremental
Optional: EWC, ER, DER++
Optimizers: adam, muon, fogo, upgd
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

from models import (get_resnet18_CIFAR10, get_resnet18_CIFAR100, get_TinyViT_CIFAR100,
                    get_VGG16_TinyImageNet, get_resnet18_TinyImageNet,
                    get_alexnet_CIFAR100)

from task import TASKS

from interventions.node_reset.redo import ReDO
from interventions.node_reset.cbp import CBP
from interventions.node_reset.snr import SNR
from interventions.shrink_and_perturb import shrink_and_perturb
from interventions.dash import dash
from interventions.parseval import parseval_loss
from interventions.fire import fire
from interventions.muon import SingleDeviceMuonWithAuxAdam
from interventions.upgd import UPGD
from interventions.fogo import get_fogo_optimizer
from interventions.cl_methods import EWC, ER, DERPlusPlus
from interventions.ogd import OGD
from interventions.gpm import GPM
from interventions.rp_ogd import RPOGD
from interventions.fogo_min import FOGOMin

# Optimizers that keep cross-task memory: created once, reused across tasks.
PERSISTENT_OPTIMIZERS = ('ogd', 'gpm', 'rp_ogd', 'fogo_min')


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
        out['optim/lr'] = pg['lr']
        out['optim/weight_decay'] = pg.get('weight_decay', 0.0)
        b = pg.get('betas', (0.9, 0.999))
        out['optim/beta1'] = b[0]; out['optim/beta2'] = b[1]
    elif name == 'muon':
        for pg in optimizer.param_groups:
            if pg.get('use_muon'):
                out['optim/muon_lr'] = pg['lr']
            else:
                out['optim/adam_lr'] = pg['lr']
    elif name == 'upgd':
        for pg in optimizer.param_groups:
            if pg.get('use_upgd'):
                out['optim/upgd_lr'] = pg['lr']
                out['optim/upgd_beta_utility'] = pg.get('beta_utility', 0.999)
                out['optim/upgd_sigma'] = pg.get('sigma', 0.001)
            else:
                out['optim/adam_lr'] = pg['lr']
    elif name == 'fogo':
        fogo_cfg = cfg.fogo if hasattr(cfg, 'fogo') else {}
        for k, v in fogo_cfg.items():
            if isinstance(v, (int, float, bool)):
                out[f'optim/fogo_{k}'] = float(v)
    return out

def compute_cl_metrics(task_acc_matrix, best_acc_per_task):
    n = len(task_acc_matrix)
    if n < 2: return {}
    last = task_acc_matrix[-1]
    avg_acc_seen = float(np.mean(last[:n]))
    forget_list, bwt_list = [], []
    for j in range(n):
        acc_now = last[j] if j < len(last) else 0.0
        best_ever = best_acc_per_task.get(j, task_acc_matrix[j][j])
        acc_when_learned = task_acc_matrix[j][j]
        forget_list.append(best_ever - acc_now)
        bwt_list.append(acc_now - acc_when_learned)
    return {
        'cl/avg_acc': avg_acc_seen, 'cl/avg_acc_seen': avg_acc_seen,
        'cl/forgetting': float(np.mean(forget_list)),
        'cl/bwt': float(np.mean(bwt_list)),
        'cl/intransigence': 1.0 - last[-1] if last else 0.0,
        'cl/n_tasks_done': float(n),
    }


def freeze_bn_layers(model):
    n_frozen = 0
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d,
                          torch.nn.SyncBatchNorm)):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
            n_frozen += 1
    return n_frozen

def unfreeze_bn_layers(model):
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d,
                          torch.nn.SyncBatchNorm)):
            m.train()
            for p in m.parameters():
                p.requires_grad = True


def get_optimizer(model, cfg, saved_codebooks=None, task_id=0):
    # ── FOGO ──────────────────────────────────────────────────────────
    if cfg.optimizer == 'fogo':
        fogo_cfg = cfg.fogo if hasattr(cfg, 'fogo') else {}

        print(f"[FOGO] task={task_id} "
              f"epsilon_lt={fogo_cfg.get('epsilon_lt', 0.05)} "
              f"gamma_lt={fogo_cfg.get('gamma_lt', 1.0)} "
              f"gamma_lt_pos={fogo_cfg.get('gamma_lt_pos', 0.15)}")

        return get_fogo_optimizer(
            model, model_type=cfg.model, lr=cfg.lr,
            codebook_state_dict=saved_codebooks,
            task_id=task_id,
            **fogo_cfg,
        )

    # ── Muon ──────────────────────────────────────────────────────────
    if cfg.optimizer == 'muon':
        if cfg.model == 'RESNET18':
            muon_p = [p for p in model.backbone.parameters() if p.ndim == 4 and p.requires_grad]
            adam_p = ([p for p in model.backbone.parameters() if p.ndim < 4 and p.requires_grad]
                      + list(model.head.parameters()))
        elif cfg.model == 'TinyViT':
            muon_p = [p for p in model.backbone.parameters() if p.ndim == 2 and p.requires_grad]
            adam_p = ([p for p in model.backbone.parameters() if p.ndim != 2 and p.requires_grad]
                      + list(model.head.parameters()))
        elif cfg.model == 'VGG16':
            muon_p = [p for p in model.backbone.parameters() if p.ndim >= 2 and p.requires_grad]
            adam_p = ([p for p in model.backbone.parameters() if p.ndim < 2 and p.requires_grad]
                      + list(model.head.parameters()))
        else:
            raise NotImplementedError(f"Muon not configured for {cfg.model}")
        return SingleDeviceMuonWithAuxAdam([
            dict(params=muon_p, use_muon=True, lr=cfg.lr),
            dict(params=adam_p, use_muon=False, lr=cfg.lr, betas=(0.9, 0.95)),
        ])

    # ── UPGD ──────────────────────────────────────────────────────────
    if cfg.optimizer == 'upgd':
        upgd_cfg = cfg.upgd if hasattr(cfg, 'upgd') else {}
        upgd_lr = upgd_cfg.get('lr', cfg.lr)           # UPGD may use its own lr
        from interventions.upgd import UPGD
        return UPGD(
            model.parameters(), lr=upgd_lr,
            weight_decay=upgd_cfg.get('weight_decay', 0.001),
            beta_utility=upgd_cfg.get('beta_utility', 0.999),
            sigma=upgd_cfg.get('sigma', 0.001),
        )

    # ── OGD (baseline; persistent) ───────────────────────────
    if cfg.optimizer == 'ogd':
        c = cfg.ogd
        return OGD(model, lr=c['lr'], momentum=c['momentum'],
                   weight_decay=c['weight_decay'],
                   n_dirs_per_task=c['n_dirs_per_task'], max_dirs=c['max_dirs'],
                   storage_dtype=c['storage_dtype'], chunk=c['chunk'])

    # ── GPM (baseline; persistent) ───────────────────────────
    if cfg.optimizer == 'gpm':
        c = cfg.gpm
        return GPM(model, lr=c['lr'], momentum=c['momentum'],
                   weight_decay=c['weight_decay'],
                   threshold_base=c['threshold_base'],
                   threshold_inc=c['threshold_inc'],
                   n_batches=c['n_batches'], max_cols=c['max_cols'],
                   project_head=c.get('project_head', True),
                   freeze_norm_after_first_task=c.get('freeze_norm_after_first_task', False),
                   rank_plus_one=c.get('rank_plus_one', True))

    # ── RP-OGD (memory-matched projected baseline; persistent) ────────
    if cfg.optimizer == 'rp_ogd':
        c = cfg.rp_ogd
        return RPOGD(model, lr=cfg.lr, momentum=c['momentum'],
                     ns_steps=c['ns_steps'], proj_dim=c['proj_dim'],
                     lambda_prox=c['lambda_prox'], seed=c['seed'],
                     dirs_per_task_per_stage=c['dirs_per_task_per_stage'],
                     max_dirs_per_stage=c['max_dirs_per_stage'],
                     store_every=c['store_every'],
                     rows_per_store=c['rows_per_store'])

    # ── FOGO-Min (minimal variant; persistent) ────────────────────────
    if cfg.optimizer == 'fogo_min':
        c = cfg.fogo_min
        return FOGOMin(model, lr=cfg.lr, momentum=c['momentum'],
                       ns_steps=c['ns_steps'], proj_dim=c['proj_dim'],
                       codebook_size=c['codebook_size'],
                       beta_ema=c['beta_ema'],
                       lambda_prox=c['lambda_prox'], seed=c['seed'])

    # ── Adam (default) ────────────────────────────────────────────────
    return torch.optim.Adam(model.parameters(), lr=cfg.lr)


def build_model(cfg):
    if cfg.model == 'RESNET18':
        if cfg.task == 'CIFAR10':
            return get_resnet18_CIFAR10()
        if cfg.task == 'CIFAR100':
            return get_resnet18_CIFAR100()
        if cfg.task == 'TinyImageNet':
            return get_resnet18_TinyImageNet(
                downsample=bool(cfg.get('resnet_downsample', False)))
        raise ValueError(f"RESNET18 not configured for task {cfg.task}")
    
    if cfg.model == 'ALEXNET':
        assert cfg.task == 'CIFAR100', "ALEXNET is only used for CIFAR100 (GPM protocol)"
        return get_alexnet_CIFAR100()

    if cfg.model == 'TinyViT':
        assert cfg.task == 'CIFAR100';      return get_TinyViT_CIFAR100()
    if cfg.model == 'VGG16':
        assert cfg.task == 'TinyImageNet';  return get_VGG16_TinyImageNet()
    raise ValueError(f"Unknown model: {cfg.model}")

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
    requested = _normalize_device_string(getattr(cfg, 'device', None))
    use_gpu_flag = bool(getattr(cfg, 'GPU', False))
    if requested is None and use_gpu_flag: requested = 'cuda'
    if requested is None: requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():
        print(f"[Warning] '{requested}' unavailable, falling back to CPU.")
        requested = 'cpu'
    return torch.device(requested)

def _run_name(cfg) -> str:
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

    device     = resolve_device(cfg)
    task       = TASKS[cfg.task](benchmark=cfg.benchmark, seed=cfg.seed,
                                 pc_valid=float(getattr(cfg, 'pc_valid', 0.0)))
    model      = build_model(cfg).to(device)
    init_model = deepcopy(model)
    criterion  = torch.nn.CrossEntropyLoss()

    is_class_il = cfg.benchmark == 'class_incremental'

    print(f"Device: {device}  |  Tasks: {task.n_chunks}  |  "
          f"Params: {count_params(model)['total']:,}")

    if cfg.redo['enable']:
        redo_handle = ReDO(model, period=cfg.redo['period'], threshold=cfg.redo['threshold'])
    if cfg.cbp['enable']:
        cbp_handle = CBP(model, period=1, replacement_rate=cfg.cbp['replacement_rate'],
                         maturity_threshold=cfg.cbp['maturity_threshold'])
    if cfg.snr['enable']:
        snr_handle = SNR(model, period=1, threshold_reset_freq=cfg.snr['tau_reset_freq'],
                         threshold_percentile=cfg.snr['tau_percentile'])

    if cfg.ewc['enable']:
        ewc_handle = EWC(model, lambda_ewc=cfg.ewc['lambda'], mode=cfg.ewc['mode'])
        print(f"[CL] EWC  lambda={cfg.ewc['lambda']}  mode={cfg.ewc['mode']}")
    if cfg.er['enable']:
        er_handle = ER(buffer_size=cfg.er['buffer_size'],
                       replay_batch_size=cfg.er['replay_batch_size'], alpha=cfg.er['alpha'])
        print(f"[CL] ER  buffer={cfg.er['buffer_size']}  alpha={cfg.er['alpha']}")
    if cfg.der_plus_plus['enable']:
        der_handle = DERPlusPlus(
            buffer_size=cfg.der_plus_plus['buffer_size'],
            replay_batch_size=cfg.der_plus_plus['replay_batch_size'],
            alpha=cfg.der_plus_plus['alpha'], beta=cfg.der_plus_plus['beta'],
            temperature=cfg.der_plus_plus['temperature'])
        print(f"[CL] DER++  buffer={cfg.der_plus_plus['buffer_size']}")

    pc    = count_params(model)
    flops = estimate_flops(model, cfg, device)
    print(f"\n{'─'*60}")
    print(f"  {cfg.benchmark.upper()}  |  {cfg.task} / {cfg.model}  |  optimizer={cfg.optimizer}")
    print(f"  device={device}  |  tasks={task.n_chunks}  |  epochs/task={cfg.n_epochs}")
    print(f"  params={pc['total']:,}  (backbone={pc['backbone']:,}  head={pc['head']:,})")
    if flops: print(f"  flops/forward={flops/1e9:.2f}G")
    print(f"{'─'*60}\n")

    wandb.init(
        project=f"{cfg.benchmark}_{cfg.task}_{cfg.model}_final",
        name=f"{_run_name(cfg)}_seed{cfg.seed}",
        config=cfg, mode="disabled" if cfg.disable_wandb else "online",
    )
    wandb.config.update({
        'model/params_total': pc['total'], 'model/params_trainable': pc['trainable'],
        'model/params_backbone': pc['backbone'], 'model/params_head': pc['head'],
        'model/flops_forward': flops if flops else -1,
        'n_tasks': task.n_chunks,
    }, allow_val_change=True)

    global_epoch = 0
    global_step  = 0
    saved_codebooks    = None
    persistent_optimizer = None
    task_acc_matrix:      List[List[float]] = []
    best_acc_per_task:    Dict[int, float]  = {}
    per_task_acc_history: Dict[int, List[float]] = {}
    # Persistent optimizers (ogd/gpm/rp_ogd/fogo_min) are built once and keep their
    # param_groups across tasks, so the lr decayed during task t-1 would otherwise
    # become task t's baseline and compound. Capture the base lr once, outside the loop.
    base_target_lr = None

    for i_iter in range(task.n_chunks):
        trainloader = task.set_level(i_iter, batch_size=cfg.batch_size)
        n_batches   = len(trainloader)
        pbar        = tqdm(range(cfg.n_epochs), leave=True)

        if cfg.optimizer in PERSISTENT_OPTIMIZERS:
            if persistent_optimizer is None:
                persistent_optimizer = get_optimizer(model, cfg, task_id=i_iter)
            optimizer = persistent_optimizer
            if hasattr(optimizer, 'begin_task'):
                optimizer.begin_task(i_iter)
        else:
            optimizer = get_optimizer(model, cfg, saved_codebooks=saved_codebooks, task_id=i_iter)
        if cfg.optimizer == 'fogo' and hasattr(optimizer, 'set_task'):
            optimizer.set_task(i_iter)
        if cfg.optimizer == 'fogo' and hasattr(optimizer, 'begin_task_snapshot'):
            optimizer.begin_task_snapshot()

        if base_target_lr is None:
            base_target_lr = [pg['lr'] for pg in optimizer.param_groups]
        target_lr = list(base_target_lr)
        warmup_rate = 0.1

        if i_iter == 0:
            wandb.config.update(optimizer_hparams(optimizer, cfg), allow_val_change=True)

        if i_iter > 0:
            if cfg.snp['coef'] > 0:
                shrink_and_perturb(model, init_model, cfg.snp['coef'])
            if cfg.full_reset['enable']:
                for (n1,p1),(n2,p2) in zip(model.named_parameters(), init_model.named_parameters()):
                    assert n1==n2; p1.data = p2.data.clone()
                for (n1,b1),(n2,b2) in zip(model.named_buffers(), init_model.named_buffers()):
                    assert n1==n2; b1.data = b2.data.clone()
            if cfg.dash['alpha'] > 0 or cfg.dash['lambda'] > 0:
                dash(model, cfg.dash['alpha'], cfg.dash['lambda'],
                     deepcopy(trainloader), criterion, device)
            if cfg.fire['enable']:
                fire(model, iteration=cfg.fire['iter_num'], is_vit=(cfg.model == "TinyViT"))

        local_step   = 0
        task_start_t = time.monotonic()
        freeze_norm_now = bool(getattr(cfg, 'freeze_norm', False)) and i_iter > 0

        # ── official GPM schedule (main_cifar100.py): lr/factor after `patience`
        #    epochs without validation improvement, stop when lr < lr_min, and
        #    restore the best-validation checkpoint at the end of the task.
        gpm_sched   = bool(getattr(cfg, 'gpm_schedule', False))
        lr_scale    = 1.0
        best_vloss  = float('inf')
        best_state  = None
        patience    = int(getattr(cfg, 'lr_patience', 6))
        pat_left    = patience
        lr_factor   = float(getattr(cfg, 'lr_factor', 2))
        lr_min_frac = float(getattr(cfg, 'lr_min', 1e-5)) / max(float(cfg.lr), 1e-12)

        for epoch in pbar:
            pbar.set_description(
                f"[{cfg.optimizer}] Task {i_iter+1}/{task.n_chunks}  "
                f"Epoch {epoch+1}/{cfg.n_epochs}")

            epoch_start_t = time.monotonic()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)

            if gpm_sched:
                lr_mult = lr_scale
            else:
                we = max(1, int(cfg.n_epochs * warmup_rate))
                lr_mult = 1.0 if (cfg.n_epochs <= 1 or epoch >= we) else float(epoch + 1) / float(we)
            for pg, t_lr in zip(optimizer.param_groups, target_lr):
                pg["lr"] = t_lr * lr_mult

            total = correct = 0
            epoch_loss     = 0.0
            epoch_fogo_log = None
            grad_norms     = []

            for inputs, labels, _, _ in trainloader:
                model.train()
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                if getattr(cfg, 'task_il_train', False):
                    cls = torch.tensor(sorted(task._task_schedule[i_iter]), device=device)
                    outputs = outputs[:, cls]
                    labels  = (labels.unsqueeze(1) == cls.unsqueeze(0)).float().argmax(1)

                _, pred = outputs.max(1)
                total   += labels.size(0)
                correct += pred.eq(labels).sum().item()

                loss = criterion(outputs, labels)
                epoch_loss += loss.item()

                if cfg.regen['coef'] > 0:
                    reg = sum(((p-p0.data)**2).sum()
                              for (_,p),(_,p0) in zip(model.named_parameters(),
                                                       init_model.named_parameters()))
                    loss = loss + cfg.regen['coef'] / 2.0 * reg
                if cfg.parseval_reg['enable']:
                    loss = loss + parseval_loss(model, scale=1) * cfg.parseval_reg['coef']
                if cfg.ewc['enable'] and i_iter > 0:
                    loss = loss + ewc_handle.penalty()
                if cfg.er['enable'] and i_iter > 0:
                    loss = loss + er_handle.replay_loss(model, device, criterion)
                if cfg.der_plus_plus['enable'] and i_iter > 0:
                    loss = loss + der_handle.replay_loss(model, device)

                if cfg.er['enable']:
                    er_handle.observe(inputs, labels)
                if cfg.der_plus_plus['enable']:
                    der_handle.observe(inputs, labels, outputs)

                optimizer.zero_grad()
                loss.backward()

                # Official GPM protocol: from task 1 on, every 1-D parameter
                # (all BatchNorm affines) is frozen. Applied to EVERY optimizer so
                # the comparison stays symmetric: without it the BN scales keep
                # drifting with each new task and no directional memory, projected
                # or codebook-based, can protect them (they are not 2-D tensors).
                if freeze_norm_now:
                    for _p in model.parameters():
                        if _p.grad is not None and _p.ndim == 1:
                            _p.grad.zero_()

                # Clip backbone and head separately to avoid head dominating
                clip_val = cfg.clip_grad_norm if cfg.clip_grad_norm > 0 else float('inf')
                bb_gn = torch.nn.utils.clip_grad_norm_(
                    model.backbone.parameters(), clip_val).item()
                hd_gn = torch.nn.utils.clip_grad_norm_(
                    model.head.parameters(), clip_val * 3).item()
                gn = (bb_gn**2 + hd_gn**2)**0.5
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

            pbar.set_postfix(loss=f"{epoch_loss/n_batches:.3f}",
                             lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                             gn=f"{float(np.mean(grad_norms)):.2f}")

            if global_epoch % cfg.log_every == 0:
                global_step += 1
                test_acc_task = task.test_task(model, device)
                test_acc_full = task.test(model, device, full=False)

                log: Dict = {
                    'train/acc': train_acc, 'train/loss': epoch_loss / max(n_batches, 1),
                    'test/acc_task': test_acc_task, 'test/acc_full': test_acc_full,
                    'task': i_iter, 'epoch_in_task': epoch,
                    'global_epoch': global_epoch, 'global_step': global_step,
                    'grad/norm_mean': float(np.mean(grad_norms)),
                    'grad/norm_max': float(np.max(grad_norms)),
                    'eff/epoch_time_s': epoch_time,
                    'eff/steps_per_s': n_batches / max(epoch_time, 1e-6),
                    'eff/peak_mem_mb': peak_mem_mb,
                }

                if is_class_il:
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
                pbar.set_postfix(loss=f"{epoch_loss/n_batches:.3f}",
                                 lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                                 tr=f"{train_acc:.3f}",
                                 task=f"{test_acc_task:.3f}",
                                 full=f"{test_acc_full:.3f}")

            if cfg.redo['enable']:
                redo_handle.apply(trainloader, optimizer)

            if gpm_sched:
                # validation loss on this task's own held-out split
                vloss = task.valid_loss(model, device, criterion)
                if vloss < best_vloss:
                    best_vloss = vloss
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    pat_left = patience
                else:
                    pat_left -= 1
                    if pat_left <= 0:
                        lr_scale /= lr_factor
                        pat_left = patience
                        if lr_scale < lr_min_frac:
                            print(f"  [gpm-sched] early stop at epoch {epoch+1} "
                                  f"(lr_scale={lr_scale:.2e})")
                            local_step += 1; global_epoch += 1
                            break

            local_step   += 1
            global_epoch += 1

        if gpm_sched and best_state is not None:
            model.load_state_dict(best_state)      # restore best-validation model

        if cfg.ewc['enable']:
            fisher_loader = task.set_level(i_iter, batch_size=cfg.batch_size)
            ewc_handle.update(fisher_loader, device, n_samples=cfg.ewc['n_samples'])

        task_time = time.monotonic() - task_start_t

        row: List[float] = []
        row_til: List[float] = []
        for j in range(i_iter + 1):
            task.level = j
            acc_j = task.test_task(model, device)
            row.append(acc_j)
            row_til.append(task.test_task_il(model, device))
            if j not in best_acc_per_task or acc_j > best_acc_per_task[j]:
                best_acc_per_task[j] = acc_j
        task.level = i_iter

        for j, acc_j in enumerate(row):
            per_task_acc_history.setdefault(j, []).append(acc_j)

        task_acc_matrix.append(row)
        acc_full_cumulative = task.test(model, device, full=False)

        task_log: Dict = {
            f'task_summary/task_{i_iter}/acc_task': row[i_iter],
            f'task_summary/task_{i_iter}/acc_full': acc_full_cumulative,
            f'task_summary/task_{i_iter}/time_s': task_time,
        }
        for j, acc_j in enumerate(row):
            task_log[f'task_summary/task_{i_iter}/acc_on_t{j}'] = acc_j
        for j, acc_j in enumerate(row_til):
            task_log[f'task_summary/task_{i_iter}/til_acc_on_t{j}'] = acc_j
        task_log[f'task_summary/task_{i_iter}/til_avg_acc'] = float(np.mean(row_til))

        if is_class_il:
            for j in range(i_iter):
                best_j = best_acc_per_task.get(j, task_acc_matrix[j][j])
                task_log[f'task_summary/task_{i_iter}/forgetting_t{j}'] = best_j - row[j]
                task_log[f'task_summary/task_{i_iter}/best_ever_t{j}'] = best_j

        if is_class_il and i_iter >= 1:
            task_log.update(compute_cl_metrics(task_acc_matrix, best_acc_per_task))
            task_log['cl/avg_acc_so_far'] = float(np.mean(row))

        wandb.log(task_log, step=global_step)

        forget_str = ""
        if is_class_il and i_iter >= 1:
            f_val = task_log.get('cl/forgetting', 0)
            b_val = task_log.get('cl/bwt', 0)
            a_val = task_log.get('cl/avg_acc_so_far', float(np.mean(row)))
            forget_str = f"  avg={a_val:.3f}  forget={f_val:.3f}  BWT={b_val:.3f}"

        print(f"\n{'─'*60}")
        print(f"  Task {i_iter+1}/{task.n_chunks} done  |  {task_time:.1f}s")
        print(f"  per-task acc (own classes): " + "  ".join(f"T{j}={a:.3f}" for j, a in enumerate(row)))
        print(f"  per-task acc (Task-IL)    : " + "  ".join(f"T{j}={a:.3f}" for j, a in enumerate(row_til))
              + f"   |  Task-IL AP so far = {float(np.mean(row_til)):.4f}")
        print(f"  acc_full={acc_full_cumulative:.3f}  avg_acc={float(np.mean(row)):.3f}{forget_str}")
        print(f"{'─'*60}")

        if cfg.optimizer in PERSISTENT_OPTIMIZERS and hasattr(optimizer, 'end_task'):
            et_loader = task.set_level(i_iter, batch_size=cfg.batch_size)
            optimizer.end_task(model, et_loader, device, criterion, task_id=i_iter)
            del et_loader

        if cfg.optimizer == 'fogo':
            has_replay = (cfg.er['enable'] or cfg.der_plus_plus['enable']) and i_iter > 0
            if has_replay:
                model.train()
                optimizer.zero_grad()
                old_loss = torch.tensor(0.0, device=device)
                if cfg.er['enable']:
                    old_loss = old_loss + er_handle.replay_loss(model, device, criterion)
                if cfg.der_plus_plus['enable']:
                    old_loss = old_loss + der_handle.replay_loss(model, device)
                if old_loss.requires_grad:
                    old_loss.backward()
                    if hasattr(optimizer, "accumulate_old_grad_scores"):
                        optimizer.accumulate_old_grad_scores(use_ns=True, ema=0.90)
                optimizer.zero_grad()

            optimizer.freeze_current_codebooks()
            saved_codebooks = optimizer.codebook_state_dict()

        del trainloader
        torch.cuda.empty_cache()
        gc.collect()

    if is_class_il and len(task_acc_matrix) >= 2:
        final = compute_cl_metrics(task_acc_matrix, best_acc_per_task)
        final['final/acc_full'] = task.test(model, device, full=True)

        for j in range(len(task_acc_matrix) - 1):
            best_j = best_acc_per_task.get(j, task_acc_matrix[j][j])
            current = task_acc_matrix[-1][j]
            final[f'final/forgetting_t{j}'] = best_j - current
            final[f'final/acc_t{j}'] = current
            final[f'final/best_ever_t{j}'] = best_j

        if hasattr(optimizer, 'memory_bytes'):
            final['final/method_memory_mb'] = optimizer.memory_bytes() / 1e6
        wandb.log(final, step=global_step)
        print(f"\n{'═'*60}")
        print(f"  FINAL RESULTS  ({cfg.task} / {cfg.model} / {cfg.optimizer})")
        print(f"  avg_acc={final['cl/avg_acc']:.3f}  forgetting={final['cl/forgetting']:.3f}  "
              f"BWT={final['cl/bwt']:.3f}  intransigence={final['cl/intransigence']:.3f}")
        for j in range(len(task_acc_matrix) - 1):
            best_j = final.get(f'final/best_ever_t{j}', 0)
            curr_j = final.get(f'final/acc_t{j}', 0)
            forg_j = final.get(f'final/forgetting_t{j}', 0)
            print(f"    T{j}: best={best_j:.3f}  final={curr_j:.3f}  forgetting={forg_j:.3f}")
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