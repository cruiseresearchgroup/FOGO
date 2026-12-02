import argparse
import math


class Config:
    def __init__(self, dictionary):
        self.__dict__.update(dictionary)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def update(self, dictionary):
        self.__dict__.update(dictionary)

    def print(self):
        print("-" * 30)
        for key, value in self.__dict__.items():
            print(f"{key}: {value}")
        print("-" * 30)


# ── Per-task protocol defaults ───────────────────────────────────────
# CIFAR-100/10-task has HALF the optimisation steps per task of
# CIFAR-10/5-task (5k vs 10k images per chunk) while asking the model to
# learn 5x more classes per task.  At 20 epochs that is 780 steps/task,
# which under-trains both the backbone and (especially) the classifier.
# 50 epochs is also the standard Mammoth / DER++ protocol for
# seq-cifar100 and seq-tinyimagenet, so this keeps the comparison fair.
_TASK_DEFAULTS = {
    'CIFAR10':      {'n_epochs': 20},
    'CIFAR100':     {'n_epochs': 50},
    'TinyImageNet': {'n_epochs': 50},
}

_N_CLASSES = {'CIFAR10': 10, 'CIFAR100': 100, 'TinyImageNet': 200}
_N_CHUNKS  = {'CIFAR10': 5,  'CIFAR100': 10,  'TinyImageNet': 10}


CONFIG = {
    'task': 'CIFAR10',
    'benchmark': 'class_incremental',
    'model': 'RESNET18',
    'optimizer': 'fogo',
    'seed': 0,
    'disable_wandb': False,

    'lr': 5e-3,
    'n_epochs': 20,
    'batch_size': 128,
    'clip_grad_norm': 0.0,
    'log_every': 2,

    'regen': {'coef': 0.0},
    'snp': {'coef': 0.0},
    'dash': {'alpha': 0.0, 'lambda': 0.0},
    'full_reset': {'enable': False},
    'parseval_reg': {'enable': False, 'coef': 0.0},
    'fire': {'enable': False, 'iter_num': 10},
    'cbp': {'enable': False, 'replacement_rate': 1e-5, 'maturity_threshold': 1000},
    'redo': {'enable': False, 'period': 1, 'threshold': 0.0},
    'snr': {'enable': False, 'tau_reset_freq': 1, 'tau_percentile': 0.0},

    'upgd': {
        'lr': 1e-3,              # override global lr
        'beta_utility': 0.999,
        'sigma': 0.001,
        'weight_decay': 0.001,
    },

    'ogd': {
        'lr': 1e-3, 'momentum': 0.0, 'weight_decay': 0.0,
        'n_dirs_per_task': 10, 'max_dirs': 200,
        'storage_dtype': 'float16', 'chunk': 8,
    },
    'gpm': {
        'lr': 0.01, 'momentum': 0.0, 'weight_decay': 0.0,
        'threshold_base': 0.97, 'threshold_inc': 0.003,
        'n_batches': 8, 'max_cols': 1024,
        # ── official protocol ──
        'project_head': False,                  # official GPM projects only k<15 = the 5 conv/fc tensors, not fc3
        'freeze_norm_after_first_task': True,   # official GPM zeroes the grad of every 1-D param from task 1 on
        'rank_plus_one': False,                 # official GPM: r = sum(cumsum(ratio) < th), no +1
    },
    
    'rp_ogd': {
        'proj_dim': 256, 'lambda_prox': 1.0, 'momentum': 0.95, 'ns_steps': 5,
        'dirs_per_task_per_stage': 20, 'max_dirs_per_stage': 200,
        'store_every': 10, 'rows_per_store': 2, 'seed': 1234,
    },
    'fogo_min': {
        'codebook_size': 96, 'proj_dim': 256, 'momentum': 0.95,
        'beta_ema': 0.96, 'lambda_prox': 1.0, 'ns_steps': 5, 'seed': 1234,
    },

    'ewc': {'enable': False, 'lambda': 0.0, 'mode': 'online', 'n_samples': 512},
    'er': {'enable': False, 'buffer_size': 200, 'replay_batch_size': 16, 'alpha': 0.25},
    'der_plus_plus': {
        # Mammoth Class-IL protocol: buffer 500 for both seq-cifar10 and seq-cifar100.
        'enable': True,
        'buffer_size': 500,
        'replay_batch_size': 32,
        'alpha': 0.1,
        'beta': 0.5,
        'temperature': 2.0,
    },

    'fogo': {
        # ── Backbone FOGO (conv layers only) ─────────────────────────
        'codebook_size': 96,
        'proj_dim': 256,
        'stage_shared_proj_dim': 256,
        'momentum': 0.97,
        'momentum_fast': 0.20,
        'ns_steps_slow': 1,
        'ns_steps_fast': 2,
        'beta_ema': 0.96,

        'epsilon_st': 0.25,
        'gamma_hi': 0.01,
        'gamma_st_min': 0.1,
        'gamma_st_max': 0.2,
        'lambda_hi': 0.05,
        'beta_r': 0.95,
        'kappa': 0.15,
        'tau_plus': 1.0,
        'tau_minus': 1.0,

        # ── Long-term protection ─────────────────────────────────────
        # The frozen bank acts as  z_bar = (I - gamma*W) z,  and the only
        # quantity that governs its behaviour is lambda_max(W):
        #   gamma*lambda = 0    -> no protection
        #   gamma*lambda = 1    -> the component is removed (OGD-like)
        #   gamma*lambda > 1    -> the update REVERSES: it climbs the loss
        # Neither 'sum=1' nor 'max=1' weight normalisation controls this
        # (sum=1 gives lambda ~ 1/K, inert on wide codebooks; max=1 gives
        # lambda ~ sum_j w_j, well above 1). lt_target_radius normalises
        # lambda_max directly, so the behaviour is invariant to d, to the
        # task count and to duplicate frozen directions.
        # lt_target_radius therefore sets the protection strength directly.
        'lt_target_radius': 0.8,
        'safe_gamma': True,        # clamp gamma_lt, gamma_lt_pos to <= 1
        'epsilon_lt': 0.001,
        'gamma_lt': 0.8,
        'gamma_lt_pos': 0.8,
        'K_frz': 200,

        # Lifetime frozen budget as a fraction of the projected dim d.
        # Total frozen directions per codebook <= rho * d, spread over
        # n_tasks_total.  At d=256, T=5, rho=0.45 this yields ~23/task,
        # i.e. the published CIFAR-10 setting; at T=10 it automatically
        # halves instead of letting the protected span cover all of R^d.
        'frozen_budget_ratio': 0.45,
        'frozen_dedup_cos': 0.90,
        'n_tasks_total': 5,        # overwritten below from the benchmark

        'lambda_c': 0.05,
        'top_r': 8,
        'xi': 0.1,
        'lambda_prox': 1.0,
        'reset_threshold': 0.10,
        'reset_every': 100,
        'update_scale': 0.2,
        'log_every': 100,
        'max_active_frozen': 48,

        # ── Head FC [512,512] — own codebook ─────────────────────────
        'head_fc_codebook_size': 48,
        'head_fc_proj_dim': 96,
        'head_fc_stage_shared_proj_dim': 96,
        'head_fc_K_frz': 20,

        # ── Classifier [n_classes,512] — tiny codebook ───────────────
        'head_codebook_size': 12,
        'head_proj_dim': 16,
        'head_stage_shared_proj_dim': 16,
        'head_K_frz': 8,

        # Short-term band threshold for the head codebooks.  The cosine
        # between random unit vectors in R^d has std 1/sqrt(d), so a
        # FIXED epsilon_st selects a rapidly shrinking fraction of
        # centroids as d grows.  At d=16 (CIFAR-10) eps=0.25 is ~1 sigma;
        # at d=128 (CIFAR-100) the same value is ~2.8 sigma and the band
        # filter on the classifier silently switches off.  Scaled below.
        'head_epsilon_st': 0.25,

        'head_gamma_lt': 1.0,
        'head_update_scale': 0.1,
        'head_lr': 1e-3,
        'adam_lr': 1e-3,

        'cb_compress_strategy': 'old_sensitive',
        'cb_usage_weight': 0.8,
        'cb_uniqueness_weight': 0.8,
        'cb_drift_weight': 1.0,
        'cb_old_weight': 2.0,

        'stage_freeze_quotas': {
            'backbone.stem': 16,
            'backbone.layer1': 18,
            'backbone.layer2': 20,
            'backbone.layer3': 20,
            'backbone.layer4': 22,
        },
        'freeze_quota_multiplier': 1.1,
    },
}


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--optimizer', type=str, default=CONFIG['optimizer'],
                        choices=['adam', 'muon', 'fogo', 'upgd', 'ogd', 'gpm', 'rp_ogd', 'fogo_min'])
    parser.add_argument('--seed', type=int, default=CONFIG['seed'])
    parser.add_argument('--lr', type=float, default=CONFIG['lr'])
    parser.add_argument('--n-epochs', type=int, default=None,
                        help='defaults to the per-task protocol value')
    parser.add_argument('--batch-size', type=int, default=CONFIG['batch_size'])
    parser.add_argument('--benchmark', type=str, default=CONFIG['benchmark'])
    parser.add_argument('--task', type=str, default=CONFIG['task'])
    parser.add_argument('--model', type=str, default=CONFIG['model'])
    parser.add_argument('--disable-wandb', action='store_true', default=CONFIG['disable_wandb'])
    parser.add_argument('--log-every', type=int, default=CONFIG['log_every'])
    parser.add_argument('--head-lr', type=float, default=None)
    parser.add_argument('--head-update-scale', type=float, default=None)
    parser.add_argument('--head-epsilon-st', type=float, default=None,
                        help='ablation: revert to 0.25 to disable the 1/sqrt(d) scaling')
    parser.add_argument('--head-codebook-size', type=int, default=None,
                        help='ablation: revert to round(1.2*n_classes) to restore C > m')
    parser.add_argument('--frozen-budget-ratio', type=float, default=None)
    parser.add_argument('--lt-target-radius', type=float, default=None,
                        help='spectral radius of the LT operator; 0 disables it')
    parser.add_argument('--fogo', action='append', default=[], metavar='KEY=VAL',
                        help='override any cfg.fogo key, repeatable. '
                             'e.g. --fogo update_scale=0.2 --fogo xi=0.3 '
                             '--fogo gamma_st_max=0.6 --fogo safe_gamma=False')
    parser.add_argument('--gamma-lt-pos', type=float, default=None)
    parser.add_argument('--derpp-enable', type=str, default=None,
                        choices=['True', 'False', 'true', 'false'],
                        help='override der_plus_plus.enable')
    parser.add_argument('--derpp-buffer-size', type=int, default=None)
    parser.add_argument('--derpp-replay-batch-size', type=int, default=None)
    parser.add_argument('--derpp-alpha', type=float, default=None)
    parser.add_argument('--derpp-beta', type=float, default=None)
    parser.add_argument('--task-il-train', type=lambda s: str(s).lower() in ('true','1','yes'), default=False)
    
    # ── official GPM protocol (Saha et al., main_cifar100.py) ──
    parser.add_argument('--gpm-schedule',  type=lambda s: s.lower() in ('true','1','yes'), default=False)
    parser.add_argument('--pc-valid',      type=float, default=0.0)
    parser.add_argument('--lr-patience',   type=int,   default=6)
    parser.add_argument('--lr-factor',     type=float, default=2)
    parser.add_argument('--lr-min',        type=float, default=1e-5)
    parser.add_argument('--no-aug',        type=lambda s: str(s).lower() in ('true','1','yes'),
                        default=False,
                        help='train without augmentation (official GPM dataloader); '
                             'leave False to keep the current setup for both methods')
    parser.add_argument('--freeze-norm',   type=lambda s: str(s).lower() in ('true','1','yes'),
                        default=False,
                        help='zero the gradient of every 1-D param (BatchNorm affines) from '
                             'task 1 on, as the official GPM code does')
    args = parser.parse_args()

    cfg = Config({k: (v.copy() if isinstance(v, dict) else v) for k, v in CONFIG.items()})
    cfg.optimizer = args.optimizer
    cfg.seed = args.seed
    cfg.lr = args.lr
    cfg.batch_size = args.batch_size
    cfg.benchmark = args.benchmark
    cfg.task = args.task
    cfg.model = args.model
    cfg.disable_wandb = args.disable_wandb
    cfg.log_every = args.log_every

    # ── official GPM protocol (Saha et al., main_cifar100.py) ──
    cfg.task_il_train = args.task_il_train
    cfg.gpm_schedule  = args.gpm_schedule
    cfg.pc_valid      = args.pc_valid
    cfg.lr_patience   = args.lr_patience
    cfg.lr_factor     = args.lr_factor
    cfg.lr_min        = args.lr_min
    cfg.freeze_norm   = args.freeze_norm
    cfg.no_aug        = args.no_aug

    cfg.n_epochs = (args.n_epochs if args.n_epochs is not None
                    else _TASK_DEFAULTS.get(cfg.task, {}).get('n_epochs', CONFIG['n_epochs']))

    # ── Capacity rule: classifier codebook scales with the class
    # structure; behavioural parameters stay at the default.
    #   C_cls  = round(1.2 * n_classes)  capped at n_classes when the
    #            gradient only supplies n_classes rows per step (C > m
    #            guarantees permanently dead centroids and constant
    #            reset churn)
    #   d_cls  = next_pow2(C_cls), capped at 256
    #   K_frz  = 4 * classes_per_task
    # Under the multi-head AlexNet protocol the head is task-private (each task
    # touches only its own rows), so the class-scaled classifier codebook does
    # not apply there.
    if (cfg.benchmark == 'class_incremental' and cfg.task in _N_CLASSES
            and cfg.model != 'ALEXNET'):
        n_cls = _N_CLASSES[cfg.task]
        n_tasks = _N_CHUNKS[cfg.task]
        cls_per_task = n_cls // n_tasks

        C_cls = int(round(1.2 * n_cls))
        if n_cls >= 20:                       # no-op on CIFAR-10 (C=12)
            C_cls = min(C_cls, n_cls)
        d_cls = min(1 << (C_cls - 1).bit_length(), 256)

        cfg.fogo['head_codebook_size'] = C_cls
        cfg.fogo['head_proj_dim'] = d_cls
        cfg.fogo['head_stage_shared_proj_dim'] = d_cls
        cfg.fogo['head_K_frz'] = 4 * cls_per_task

        # Band threshold ~ 1/sqrt(d) so the fraction of centroids inside
        # the band is invariant to the classifier width.  Exactly 0.25 at
        # d=16, i.e. unchanged on CIFAR-10.
        cfg.fogo['head_epsilon_st'] = round(0.25 * math.sqrt(16.0 / d_cls), 4)

        # Sampled-protection coverage and frozen-bank cap scale with the
        # task count (both reproduce the CIFAR-10 values at n_tasks = 5).
        cfg.fogo['n_tasks_total'] = n_tasks
        cfg.fogo['max_active_frozen'] = int(round(9.6 * n_tasks))   # 48 @ 5 tasks
        cfg.fogo['K_frz'] = 40 * n_tasks                            # 200 @ 5 tasks

    # ── AlexNet / official GPM protocol (paper Table 7, App. E.2.2) ───────
    # The fogo dict above uses ResNet-18 stage names, which match nothing in
    # AlexNet. They are dropped here; get_fogo_optimizer installs the AlexNet
    # stages (conv1, conv2, conv3, fc1, fc2) with d = n for each layer.
    if cfg.model == 'ALEXNET':
        for k in ('stage_freeze_quotas', 'layer_overrides'):
            cfg.fogo.pop(k, None)
        cfg.fogo['n_tasks_total'] = _N_CHUNKS.get(cfg.task, 10)

        # The head is task-private under the multi-head protocol: a small codebook.
        cfg.fogo['head_codebook_size'] = 12
        cfg.fogo['head_proj_dim'] = 16
        cfg.fogo['head_stage_shared_proj_dim'] = 16
        cfg.fogo['head_K_frz'] = 4
        cfg.fogo['head_epsilon_st'] = 0.25

        # ── Long-term memory: second-order (paper Section 4.2.3) ────────────
        # Within a task each layer accumulates the covariance of its filtered
        # update rows, Psi = rho * Psi + sum_i z_i z_i^T (rho = lt_act_decay).
        # At each task boundary the leading eigenvectors are added to an
        # orthonormal basis Q until the basis captures a fraction
        # lt_act_th_base + lt_act_th_inc * task of the energy, with at most the
        # per-layer quota per task and frozen_budget_ratio * n in total. Later
        # updates are projected out of span(Q) (hard projection, gamma_lt = 1).
        cfg.fogo['lt_grad_cov'] = True
        cfg.fogo['lt_act_decay'] = 0.9          # rho
        cfg.fogo['lt_act_th_base'] = 0.97
        cfg.fogo['lt_act_th_inc'] = 0.003
        cfg.fogo['frozen_budget_ratio'] = 0.5   # lifetime cap n/2 per layer
        cfg.fogo['update_scale'] = 0.02         # backbone update scale sigma
        cfg.fogo['head_update_scale'] = 0.01

        # Random projection instead of d = n (off: the paper uses d = n here).
        cfg.fogo['lt_compact_proj'] = False
        cfg.fogo['lt_compact_dim'] = 256
        # Frozen-centroid long-term memory with its own quotas
        # (only used with lt_grad_cov=False).
        cfg.fogo['lt_legacy_cb'] = False

        cfg.fogo['lt_hard_project'] = True
        cfg.fogo['lt_rowspace_project'] = False  # d = n: the projected space is the row space
        cfg.fogo['lt_target_radius'] = 1.0
        cfg.fogo['gamma_lt'] = 1.0
        cfg.fogo['gamma_lt_pos'] = 0.5
        cfg.fogo['epsilon_lt'] = 0.02
        cfg.fogo['max_active_frozen'] = 4096     # use every stored direction
        cfg.fogo['frozen_dedup_cos'] = 0.95      # frozen-centroid memory only

        # Options of the frozen-centroid memory, off by default.
        cfg.fogo['lt_age_power'] = 0.0
        cfg.fogo['lt_two_stage'] = False
        cfg.fogo['cb_energy_basis'] = False
        cfg.fogo['cb_energy_th'] = 0.97
        cfg.fogo['cb_energy_select'] = False
        cfg.fogo['cb_min_residual'] = 0.20

        # Short-term part and codebook (App. E.2.2).
        cfg.fogo['lambda_prox'] = 5.0
        cfg.fogo['beta_ema'] = 0.995
        cfg.fogo['reset_every'] = 1000
        cfg.fogo['reset_threshold'] = 0.02

    if args.head_lr is not None:
        cfg.fogo['head_lr'] = args.head_lr
    if args.head_update_scale is not None:
        cfg.fogo['head_update_scale'] = args.head_update_scale
    if args.head_epsilon_st is not None:
        cfg.fogo['head_epsilon_st'] = args.head_epsilon_st
    if args.head_codebook_size is not None:
        cfg.fogo['head_codebook_size'] = args.head_codebook_size
    if args.frozen_budget_ratio is not None:
        cfg.fogo['frozen_budget_ratio'] = args.frozen_budget_ratio
    if args.lt_target_radius is not None:
        cfg.fogo['lt_target_radius'] = args.lt_target_radius
    if args.gamma_lt_pos is not None:
        cfg.fogo['gamma_lt_pos'] = args.gamma_lt_pos

    # ── Generic fogo overrides (applied last, wins over everything) ──
    def _coerce(v):
        low = v.strip().lower()
        if low in ('true', 'false'):
            return low == 'true'
        if low in ('none', 'null'):
            return None
        try:
            return int(v)
        except ValueError:
            pass
        try:
            return float(v)
        except ValueError:
            return v
    for item in args.fogo:
        if '=' not in item:
            raise SystemExit(f"--fogo expects KEY=VAL, got {item!r}")
        key, _, val = item.partition('=')
        key = key.strip()
        if key not in cfg.fogo:
            raise SystemExit(
                f"--fogo: unknown key {key!r}. Valid keys:\n  "
                + "\n  ".join(sorted(cfg.fogo)))
        cfg.fogo[key] = _coerce(val)
        print(f"[config] fogo.{key} = {cfg.fogo[key]!r}  (--fogo override)")

    if args.derpp_enable is not None:
        cfg.der_plus_plus['enable'] = args.derpp_enable.lower() == 'true'
    if args.derpp_buffer_size is not None:
        cfg.der_plus_plus['buffer_size'] = args.derpp_buffer_size
    if args.derpp_replay_batch_size is not None:
        cfg.der_plus_plus['replay_batch_size'] = args.derpp_replay_batch_size
    if args.derpp_alpha is not None:
        cfg.der_plus_plus['alpha'] = args.derpp_alpha
    if args.derpp_beta is not None:
        cfg.der_plus_plus['beta'] = args.derpp_beta
    return cfg