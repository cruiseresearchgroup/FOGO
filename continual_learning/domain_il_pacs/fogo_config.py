"""
fogo_config.py — FOGO hyperparameter profiles for PACS domain-incremental learning.

Profiles (auto-selected based on domain order + external CL method):
    default                  Orders 0, 1 — FOGO standalone
    sketch_first             Order 2 (sketch first) — FOGO standalone
    default_with_reg         Orders 0, 1 + EWC
    sketch_first_with_reg    Order 2 + EWC
    default_with_replay      Orders 0, 1 + ER / DER++
    sketch_first_with_replay Order 2 + ER / DER++

Usage in train.py:
    from fogo_config import get_fogo_config
    fogo_cfg = get_fogo_config(schedule, has_reg=..., has_replay=...)
    cfg.fogo.update(fogo_cfg)
"""

# ── shared base ───────────────────────────────────────────────────────────────

_BASE = {
    'codebook_size':      64,
    'proj_dim':          128,
    'K_frz':              32,
    'head_codebook_size': 32,
    'head_proj_dim':      64,

    'momentum':       0.95,
    'momentum_fast':  0.35,
    'ns_steps_slow':  5,
    'ns_steps_fast':  5,
    'beta_ema':       0.97,
    'xi':             0.3,

    'epsilon_st': 0.15,
    'gamma_hi':   0.02,
    'lambda_hi':  0.1,
    'beta_r':     0.95,
    'kappa':      0.15,
    'tau_plus':   1.0,
    'tau_minus':  1.0,

    'lambda_c':        0.05,
    'top_r':           12,
    'lambda_prox':     1.0,
    'reset_threshold': 0.10,
    'reset_every':     50,
    'log_every':       100,

    'cb_compress_strategy':  'hybrid',
    'cb_usage_weight':       1.0,
    'cb_uniqueness_weight':  1.0,

    'replay_enable':        False,
    'replay_batch_size':    16,
    'replay_strength':      0.0,
    'replay_rho':           5.0,
    'replay_trigger_only':  False,
    'replay_min_cos':       0.0,
    'head_replay_strength': 0.0,
}


# ══════════════════════════════════════════════════════════════════════════════
#  FOGO standalone
# ══════════════════════════════════════════════════════════════════════════════

_DEFAULT = {
    **_BASE,
    'head_K_frz':        12,
    'gamma_st_min':      0.1,
    'gamma_st_max':      0.3,

    'epsilon_lt':        0.10,
    'gamma_lt':          0.20,
    'head_gamma_lt':     0.10,

    'update_scale':      0.1,
    'head_update_scale': 0.1,
    'cb_drift_weight':   0.5,
    'stage_freeze_quotas': {
        'backbone.stem':   0,
        'backbone.layer1': 2,
        'backbone.layer2': 4,
        'backbone.layer3': 8,
        'backbone.layer4': 12,
        'head.classifier': 2,
    },
}

_SKETCH_FIRST = {
    **_BASE,
    'head_K_frz':        4,
    'gamma_st_min':      0.1,
    'gamma_st_max':      0.3,

    'epsilon_lt':        0.05,
    'gamma_lt':          0.35,
    'head_gamma_lt':     0.1,

    'update_scale':      0.2,
    'head_update_scale': 0.2,
    'cb_drift_weight':   0.2,
    'stage_freeze_quotas': {
        'backbone.stem':   0,
        'backbone.layer1': 2,
        'backbone.layer2': 4,
        'backbone.layer3': 6,
        'backbone.layer4': 8,
        'head.classifier': 2,
    },
}


# ══════════════════════════════════════════════════════════════════════════════
#  FOGO + EWC (regularisation — lighter FOGO protection)
# ══════════════════════════════════════════════════════════════════════════════

_DEFAULT_WITH_REG = {
    **_BASE,
    'head_K_frz':        8,
    'gamma_st_min':      0.05,
    'gamma_st_max':      0.35,

    'epsilon_lt':        0.10,
    'gamma_lt':          0.15,
    'head_gamma_lt':     0.1,

    'update_scale':      0.12,
    'head_update_scale': 0.12,
    'cb_drift_weight':   0.3,
    'stage_freeze_quotas': {
        'backbone.stem':   0,
        'backbone.layer1': 2,
        'backbone.layer2': 3,
        'backbone.layer3': 5,
        'backbone.layer4': 8,
        'head.classifier': 2,
    },
}

_SKETCH_FIRST_WITH_REG = {
    **_BASE,
    'head_K_frz':        2,
    'gamma_st_min':      0.05,
    'gamma_st_max':      0.2,

    'epsilon_lt':        0.10,
    'gamma_lt':          0.25,
    'head_gamma_lt':     0.10,

    'update_scale':      0.25,
    'head_update_scale': 0.25,
    'cb_drift_weight':   0.1,
    'stage_freeze_quotas': {
        'backbone.stem':   0,
        'backbone.layer1': 1,
        'backbone.layer2': 1,
        'backbone.layer3': 2,
        'backbone.layer4': 3,
        'head.classifier': 2,
    },
}


# ══════════════════════════════════════════════════════════════════════════════
#  FOGO + ER / DER++ (replay — FOGO acts as gradient conditioner only)
# ══════════════════════════════════════════════════════════════════════════════

_DEFAULT_WITH_REPLAY = {
    **_BASE,
    'head_K_frz':        4,
    'gamma_st_min':      0.0,
    'gamma_st_max':      0.2,

    'epsilon_lt':        0.20,
    'gamma_lt':          0.10,
    'head_gamma_lt':     0.05,

    'update_scale':      0.2,
    'head_update_scale': 0.2,
    'cb_drift_weight':   0.15,
    'stage_freeze_quotas': {
        'backbone.stem':   0,
        'backbone.layer1': 1,
        'backbone.layer2': 2,
        'backbone.layer3': 3,
        'backbone.layer4': 5,
        'head.classifier': 2,
    },
}

_SKETCH_FIRST_WITH_REPLAY = {
    **_BASE,
    'head_K_frz':        0,
    'gamma_st_min':      0.0,
    'gamma_st_max':      0.1,

    'epsilon_lt':        0.20,
    'gamma_lt':          0.05,
    'head_gamma_lt':     0.05,

    'update_scale':      0.3,
    'head_update_scale': 0.3,
    'cb_drift_weight':   0.0,
    'stage_freeze_quotas': {
        'backbone.stem':   0,
        'backbone.layer1': 0,
        'backbone.layer2': 0,
        'backbone.layer3': 1,
        'backbone.layer4': 2,
        'head.classifier': 0,
    },
}

# ══════════════════════════════════════════════════════════════════════════════
#  Selector
# ══════════════════════════════════════════════════════════════════════════════

def get_fogo_config(
    domain_schedule: list = None,
    has_reg: bool = False,
    has_replay: bool = False,
) -> dict:
    """
    Return the right FOGO config profile.

    Args:
        domain_schedule: list of domain names, e.g. ['sketch', 'photo', ...].
        has_reg:         True if EWC is enabled (parameter regularisation).
        has_replay:      True if ER or DER++ is enabled (data replay).

    Returns:
        dict of FOGO hyperparameters.
    """
    sketch = (domain_schedule
              and len(domain_schedule) > 0
              and domain_schedule[0] == 'sketch')

    if sketch:
        if has_replay:  return dict(_SKETCH_FIRST_WITH_REPLAY)
        if has_reg:     return dict(_SKETCH_FIRST_WITH_REG)
        return dict(_SKETCH_FIRST)
    else:
        if has_replay:  return dict(_DEFAULT_WITH_REPLAY)
        if has_reg:     return dict(_DEFAULT_WITH_REG)
        return dict(_DEFAULT)