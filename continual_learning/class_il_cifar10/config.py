import argparse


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


CONFIG = {
    'task': 'CIFAR10',
    'benchmark': 'class_incremental',
    'model': 'RESNET18',
    'optimizer': 'fogo',
    'task_order': 'main',
    'seed': 0,
    'disable_wandb': False,

    'lr': 2e-3,
    'n_epochs': 20,
    'batch_size': 128,
    'clip_grad_norm': 2.0,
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
        'lr': 2e-3,              # override global lr
        'beta_utility': 0.999,
        'sigma': 0.001,
        'weight_decay': 0.001,
    },

    'ewc': {'enable': False, 'lambda': 0.0, 'mode': 'online', 'n_samples': 512},
    'er': {'enable': False, 'buffer_size': 200, 'replay_batch_size': 16, 'alpha': 0.25},
    # DER++ is the base continual-learning method, with the same settings for
    # every optimizer; only the optimizer changes.
    'der_plus_plus': {
        'enable': True,
        'buffer_size': 200,
        'replay_batch_size': 16,
        'alpha': 0.25,
        'beta': 0.25,
        'temperature': 2.0,
    },

    'fogo': {
        # ── Backbone FOGO (conv layers only) ─────────────────────────
        'codebook_size': 96,
        'proj_dim': 256,
        'stage_shared_proj_dim': 256,
        'momentum': 0.97,           # mu_s (slow stream)
        'momentum_fast': 0.20,      # mu_f (fast stream)
        'ns_steps_slow': 4,         # K_s Newton-Schulz steps
        'ns_steps_fast': 4,         # K_f Newton-Schulz steps
        'beta_ema': 0.96,           # codebook EMA rate

        'epsilon_st': 0.25,
        'gamma_hi': 0.01,
        'gamma_st_min': 0.15,
        'gamma_st_max': 0.40,
        'lambda_hi': 0.05,
        'beta_r': 0.95,
        'kappa': 0.15,
        'tau_plus': 1.0,
        'tau_minus': 1.0,

        # long-term protection; importance weights are rescaled so that
        # lambda_max(Omega) <= 1 (lt_target_radius = 1.0, App. D.4)
        'epsilon_lt': 0.001,
        'gamma_lt': 1.0,            # anti-aligned directions
        'gamma_lt_pos': 1.0,        # aligned directions
        'K_frz': 200,

        'lambda_c': 0.05,
        'top_r': 8,
        'xi': 0.20,                 # SLERP weight of the fast stream
        'lambda_prox': 1.0,
        'reset_threshold': 0.10,
        'reset_every': 50,
        'update_scale': 0.1,
        'log_every': 100,
        'max_active_frozen': 48,

        # ── Head FC [512,512] — own codebook ─────────────────────────
        # 512 rows/step → moderate codebook
        'head_fc_codebook_size': 48,
        'head_fc_proj_dim': 96,
        'head_fc_stage_shared_proj_dim': 96,
        'head_fc_K_frz': 20,               # frozen centroids per task

        # ── Classifier [10,512] — tiny codebook ─────────────────────
        # 10 rows/step → ~1 centroid per class
        'head_codebook_size': 12,          # C=12, about one centroid per class
        'head_proj_dim': 16,               # d=16
        'head_stage_shared_proj_dim': 16,
        'head_K_frz': 8,                   # frozen centroids per task

        'head_gamma_lt': 1.0,
        'head_update_scale': 0.05,
        'head_lr': 5e-4,
        'adam_lr': 5e-4,

        'cb_compress_strategy': 'old_sensitive',
        'cb_usage_weight': 0.8,
        'cb_uniqueness_weight': 0.8,
        'cb_drift_weight': 1.0,
        'cb_old_weight': 2.0,

        # centroids frozen at each task boundary (App. E.2.2): 21 per backbone
        # stage, 20 for the head FC (head_fc_K_frz), 8 for the classifier (head_K_frz)
        'stage_freeze_quotas': {
            'backbone.stem': 21,
            'backbone.layer1': 21,
            'backbone.layer2': 21,
            'backbone.layer3': 21,
            'backbone.layer4': 21,
        },
        'freeze_quota_multiplier': 1.0,
    },
}



# ═══════════════════════════════════════════════════════════════════════════
#  Lighter FOGO variants (paper App. G.1, Table 10). Each one is full FOGO with
#  some mechanisms switched off; update normalisation, layer partitioning,
#  learning rates and capacity (d, C) are shared with full FOGO.
#
#  fogo_min_lt is the configuration we recommend when simplicity matters:
#  orthogonalized momentum, one projected codebook with constant conflict
#  removal (gamma_st = 0.4) and hard long-term protection (gamma_lt = 1).
# ═══════════════════════════════════════════════════════════════════════════
FOGO_VARIANTS = {
    # FOGO-Min: orthogonalization + one projected codebook + conflict removal.
    # Off: fast stream and SLERP (xi = 0), over-alignment deflation, adaptive
    # gamma_st, long-term protection, codebook decorrelation.
    'fogo_min': {
        'xi': 0.0,
        'gamma_hi': 0.0,
        'gamma_st_min': 0.40, 'gamma_st_max': 0.40,
        'gamma_lt': 0.0, 'gamma_lt_pos': 0.0, 'head_gamma_lt': 0.0,
        'lambda_c': 0.0,
    },
    # FOGO-Min+LT: FOGO-Min plus long-term protection (gamma_lt inherited from
    # the 'fogo' block, i.e. the hard setting gamma_lt = 1).
    'fogo_min_lt': {
        'xi': 0.0,
        'gamma_hi': 0.0,
        'gamma_st_min': 0.40, 'gamma_st_max': 0.40,
        'lambda_c': 0.0,
    },
}

def get_config():
    parser = argparse.ArgumentParser(description='Class-IL CIFAR-10 with DER++ (FOGO paper, Fig. 3 / Tables 5, 10).')
    parser.add_argument('--optimizer', type=str, default=CONFIG['optimizer'],
                        choices=['adam', 'muon', 'upgd', 'fogo'] + list(FOGO_VARIANTS),
                        help="fogo: full FOGO | fogo_min_lt (lighter version) | fogo_min | adam | muon | upgd")
    parser.add_argument('--task-order', type=str, default=CONFIG['task_order'], choices=['main', 'order1', 'order2'],
                        help="CIFAR-10 class order: main = [[0,1],[2,3],[4,5],[6,7],[8,9]] (Fig. 3), "
                             "order1 / order2 = the two orders of Table 5")
    parser.add_argument('--seed', type=int, default=CONFIG['seed'])
    parser.add_argument('--lr', type=float, default=CONFIG['lr'])
    parser.add_argument('--n-epochs', type=int, default=CONFIG['n_epochs'])
    parser.add_argument('--batch-size', type=int, default=CONFIG['batch_size'])
    parser.add_argument('--benchmark', type=str, default=CONFIG['benchmark'])
    parser.add_argument('--task', type=str, default=CONFIG['task'])
    parser.add_argument('--model', type=str, default=CONFIG['model'])
    parser.add_argument('--disable-wandb', action='store_true', default=CONFIG['disable_wandb'])
    parser.add_argument('--log-every', type=int, default=CONFIG['log_every'])
    args = parser.parse_args()

    cfg = Config({k: (v.copy() if isinstance(v, dict) else v) for k, v in CONFIG.items()})
    cfg.optimizer = args.optimizer
    cfg.task_order = args.task_order
    cfg.seed = args.seed
    cfg.lr = args.lr
    cfg.n_epochs = args.n_epochs
    cfg.batch_size = args.batch_size
    cfg.benchmark = args.benchmark
    cfg.task = args.task
    cfg.model = args.model
    cfg.disable_wandb = args.disable_wandb
    cfg.log_every = args.log_every
    return cfg
