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
    'eval_curve_every': 3,
    # ── continual learning methods ────────────────────────────────────────────────
    'ewc': {
        'enable':     False,
        'lambda':     5_000.0,   # regularisation strength
        'mode':       'online',  # 'online' (accumulate Fisher) | 'per_task'
        'n_samples':  1024,      # samples used to estimate Fisher after each task
    },
    'er': {
        'enable':           False,
        'buffer_size':      100,   # max stored (x, y) pairs
        'replay_batch_size': 32,
        'alpha':             1.0,  # weight of replay CE loss
    },
    'der_plus_plus': {
        'enable':           False,
        'buffer_size':      100,   # max stored (x, y, logits) triples
        'replay_batch_size': 32,
        'alpha':             0.1,  # weight of soft distillation (MSE) loss
        'beta':              0.5,  # weight of hard-label replay (CE) loss
        'temperature':       1.0,  # logit temperature (1.0 = no softening)
    },

    # ── interventions ─────────────────────────────────────────────────────────
    'regen': {'coef': 0.},
    'snp':   {'coef': 0.},
    'dash':  {'alpha': 0., 'lambda': 0.},
    'full_reset':    {'enable': False},
    'parseval_reg':  {'enable': False, 'coef': 1e-3},
    'fire':  {'enable': False, 'iter_num': 3},
    'cbp':   {'enable': False, 'replacement_rate': 1e-5, 'maturity_threshold': 1000},
    'redo':  {'enable': False, 'period': 1, 'threshold': 0.01},
    'snr':   {'enable': False, 'tau_percentile': 0.98, 'tau_reset_freq': 16},

    # ── FOGO ('fogo' in the code) ──────────────────────────────────────────────
    # Base settings. For PACS, train.py overwrites them with the profile that
    # fogo_config.py selects from the domain order and the CL method.
    'fogo': {
        # Capacity
        'codebook_size': 64,
        'proj_dim': 128,
        'K_frz': 32,
        'head_codebook_size': 32,
        'head_proj_dim': 64,
        'head_K_frz': 4,              # d=7: a few centroids span the head

        # Stream blending
        'momentum': 0.95,
        'momentum_fast': 0.35,
        'ns_steps_slow': 5,
        'ns_steps_fast': 5,
        'beta_ema': 0.97,
        'xi': 0.4,

        # Short-term filter
        'epsilon_st': 0.15,
        'gamma_hi': 0.02,
        'gamma_st_min': 0.1,
        'gamma_st_max': 0.4,
        'lambda_hi': 0.1,
        'beta_r': 0.95,
        'kappa': 0.15,
        'tau_plus': 1.0,
        'tau_minus': 1.0,

        # Long-term protection (backbone and head)
        'epsilon_lt': 0.12,
        'gamma_lt': 0.5,
        'head_gamma_lt': 0.2,

        # Codebook learning and update scale
        'lambda_c': 0.05,
        'top_r': 12,
        'lambda_prox': 1.0,
        'reset_threshold': 0.10,
        'reset_every': 50,
        'update_scale': 0.15,
        'head_update_scale': 0.15,
        'log_every': 100,

        # Codebook compression at task boundaries
        'cb_compress_strategy': 'hybrid',
        'cb_usage_weight': 1.0,
        'cb_uniqueness_weight': 1.0,
        'cb_drift_weight': 0.3,

        # Replay DISABLED
        'replay_enable': False,
        'replay_batch_size': 16,
        'replay_strength': 0.0,
        'replay_rho': 5.0,
        'replay_trigger_only': False,
        'replay_min_cos': 0.0,
        'head_replay_strength': 0.0,
    },

    # ── training ──────────────────────────────────────────────────────────────
    'optimizer':    'fogo',      # adam | muon | fogo
    'lr':           5e-5,
    'n_epochs':     15,
    'clip_grad_norm': 1.0,       # universal grad clip (applied for both FOGO and Adam)
    'batch_size':   32,

    # ── experiment ────────────────────────────────────────────────────────────
    'benchmark': 'domain_incremental',

    'task':  'PACS',
    'model': 'RESNET18_PACS',

    'order_idx': 0,
    'pacs_root': '',
    'pretrained': True,

    'log_every':     1,
    'seed':          0,
    'disable_wandb': False,
}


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
    return Config(default_config)