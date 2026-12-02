class Config:
    def __init__(self, dictionary):
        self.__dict__.update(dictionary)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def update(self, dictionary):
        self.__dict__.update(dictionary)

    def __repr__(self):
        return f"Config({self.__dict__})"

    def print(self):
        print("-" * 30)
        for key, value in self.__dict__.items():
            print(f"{key}: {value}")
        print("-" * 30)


CONFIG = {
    # ── interventions ─────────────────────────────────────────────────────────
    'regen': {'coef': 0.},
    'snp':   {'coef': 0.},
    'dash':  {'alpha': 0., 'lambda': 0.},
    'full_reset':    {'enable': False},
    'parseval_reg':  {'enable': False, 'coef': 1e-3},
    'fire':  {'enable': False, 'iter_num': 10},
    'cbp':   {'enable': False, 'replacement_rate': 1e-5, 'maturity_threshold': 1000},
    'redo':  {'enable': False, 'period': 1, 'threshold': 0.01},
    'snr':   {'enable': False, 'tau_percentile': 0.98, 'tau_reset_freq': 16},

    # ── CL methods (all disabled by default for pure FOGO stress test) ───────
    'ewc': {
        'enable':    False,
        'lambda':    100.0,
        'mode':      'online',     # 'online' | 'ewc'
        'n_samples': 200,
    },
    'er': {
        'enable':           False,
        'buffer_size':      100,
        'replay_batch_size': 32,
        'alpha':            1.0,
    },
    'der_plus_plus': {
        'enable':           False,
        'buffer_size':      500,
        'replay_batch_size': 32,
        'alpha':            0.5,
        'beta':             0.5,
        'temperature':      2.0,
    },

    # FOGO hyperparameters: FOGO_CONFIG below (paper App. E.1), shared by CIFAR-10 and CIFAR-100.
    'fogo': {},

    # ── training ──────────────────────────────────────────────────────────────
    'optimizer':    'fogo',      # adam | muon | fogo
    'lr':           1e-3,
    'n_epochs':     50,
    'clip_grad_norm': 2.0,
    'batch_size':   128,

    # ── experiment ────────────────────────────────────────────────────────────
    # benchmark: 'normal' | 'class_incremental' | 'toy_imbalanced'
    #
    # normal:
    #   single chunk, full dataset — standard training
    #
    # class_incremental:
    #   no replay, true forgetting pressure
    #   CIFAR-10:      5 tasks × 2 classes
    #   CIFAR-100:    10 tasks × 10 classes
    #   TinyImageNet: 10 tasks × 20 classes
    #
    # toy_imbalanced (used in the paper, CIFAR-10 and CIFAR-100):
    #   single chunk. With split_strategy='class_rare' (paper protocol) the rare
    #   classes keep rare_ratio of their training images; with 'random' or
    #   'feature' each class is split into dominant (80%) / non-dominant (20%)
    #   subsets. Forgetting is tracked on the rare / non-dominant part.
    #
    #   long_tail (split_strategy='long_tail'):
    #     LDAM-DRW-style profile. Train is long-tailed, test stays balanced.
    #     CIFAR-100 IF=100 -> n_max=500, n_min=5, ~10.8k train images.
    #     Reported per Many/Medium/Few bucket, not just overall top-1.
    'benchmark': 'toy_imbalanced',
    'dominant_ratio': 0.8,        # toy_imbalanced: random/feature strategies
    'split_strategy': 'class_rare',  # 'random' | 'feature' | 'class_rare' | 'long_tail'
    'rare_classes': 'auto',       # class_rare: 'auto' | '4-8' | '6,8' | 'half' | 'first:N' | 'last:N'
                                  #   'auto' = paper protocol: CIFAR-10 '4-8' (5 of 10 rare),
                                  #            CIFAR-100 'half' (classes 50-99 rare)
    'rare_ratio': 0.1,            # class_rare: keep this fraction of rare class data

    # ── long-tail ─────────────────────────────────────────────────────────────
    'imbalance_factor': 100,      # IF = n_max / n_min. Standard: 10 | 50 | 100
    'imbalance_type':   'exp',    # 'exp' | 'step'
    'loss_type':        'ce',     # 'ce' | 'balanced_softmax' | 'logit_adjust'
    'la_tau':           1.0,      # logit_adjust strength (tau=1 == balanced_softmax)

    'task':  'CIFAR10',    # CIFAR10 | CIFAR100 | TinyImageNet
    'model': 'RESNET18',   # RESNET18 | TinyViT | VGG16

    'log_every':     1,
    'seed':          0,
    'disable_wandb': False,
}



# ══════════════════════════════════════════════════════════════════════════════
#  FOGO hyperparameters, paper App. E.1.
#  The same values are used for CIFAR-10 and CIFAR-100 (App. F.1: no per-dataset tuning).
#  Long-term protection is inactive here: this is single-task training, so the
#  frozen bank stays empty and epsilon_lt / gamma_lt / K_frz have no effect.
#  Any value can still be overridden on the command line, e.g. --fogo-xi 0.
# ══════════════════════════════════════════════════════════════════════════════
FOGO_CONFIG = {
    'codebook_size': 96,           # C
    'proj_dim': 128,               # d
    'momentum': 0.97,              # mu_s
    'momentum_fast': 0.35,         # mu_f
    'ns_steps_slow': 5,            # K_s
    'ns_steps_fast': 5,            # K_f
    'xi': 0.25,                    # SLERP weight of the fast stream
    'beta_ema': 0.95,
    'epsilon_st': 0.15,
    'gamma_hi': 0.05,
    'gamma_st_min': 0.10,
    'gamma_st_max': 0.30,
    'lambda_hi': 0.10,
    'beta_r': 0.95,
    'kappa': 0.15,
    'tau_plus': 1.0,
    'tau_minus': 1.0,
    'epsilon_lt': 0.03,            # inactive in single-task training
    'gamma_lt': 0.45,              # inactive in single-task training
    'K_frz': 32,                   # inactive in single-task training
    'lambda_c': 0.10,              # codebook decorrelation
    'top_r': 8,
    'lambda_prox': 1.0,
    'reset_threshold': 0.03,
    'reset_every': 50,
    'update_scale': 0.1,
    'log_every': 100,
    'replay_enable': False,
    'replay_batch_size': 16,
    'replay_strength': 0.0,
    'replay_rho': 5.0,
    'replay_trigger_only': False,
    'replay_min_cos': 0.00,
    'head_codebook_size': 64,
    'head_proj_dim': 128,
    'head_gamma_lt': 0.45,
    'head_K_frz': 8,
    'head_update_scale': 0.1,
    'head_replay_strength': 0.0,
    'cb_compress_strategy': 'hybrid',
    'cb_usage_weight': 1.0,
    'cb_uniqueness_weight': 1.0,
    'cb_drift_weight': 1.0,
}
CONFIG['fogo'] = FOGO_CONFIG

# rare classes of the class_rare split (paper protocol); only the split differs between datasets
DEFAULT_RARE_CLASSES = {'CIFAR10': '4-8', 'CIFAR100': 'half'}

import argparse

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def get_config():
    parser = argparse.ArgumentParser(description='Train Config')

    def add_arguments(parser, config, prefix=''):
        for key, value in config.items():
            arg_name = f"--{prefix}{key}".replace('_', '-')
            if isinstance(value, dict):
                add_arguments(parser, value, prefix=f"{prefix}{key}-")
            else:
                arg_type = type(value)
                if arg_type == bool:
                    parser.add_argument(arg_name, type=str2bool, default=value)
                elif value is None:
                    parser.add_argument(arg_name, default=value)
                else:
                    parser.add_argument(arg_name, type=arg_type, default=value)

    from copy import deepcopy
    default_config = deepcopy(CONFIG)
    add_arguments(parser, default_config)
    args = parser.parse_args()

    def update_config(config, args, prefix=''):
        for key, value in config.items():
            arg_name = f"{prefix}{key}"
            if isinstance(value, dict):
                update_config(value, args, prefix=f"{prefix}{key}_")
            elif hasattr(args, arg_name):
                config[key] = getattr(args, arg_name)

    update_config(default_config, args)
    if default_config.get('rare_classes') == 'auto':
        default_config['rare_classes'] = DEFAULT_RARE_CLASSES.get(default_config['task'], '4-8')
    return Config(default_config)