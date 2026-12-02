import os
import sys
import math
import time
import pickle
from contextlib import nullcontext
from runpy import run_path
from ast import literal_eval

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT


# I/O & RUN CONTROL
root_dir = "./"
data_path = "data/openwebtext-bin"      # output of data/openwebtext/prepare.py
out_dir = "out"
init_from = "scratch"                    # 'scratch' | 'resume' | 'gpt2*'
eval_only = False
always_save_checkpoint = False

# LOGGING
wandb_log = False
wandb_project = "gpt2"
wandb_run_name = "gpt2"
log_interval = 10
eval_interval = 1000
eval_iters = 200

# DATA & BATCHING
dataset = "openwebtext-bin"
block_size = 1024
batch_size = 12
gradient_accumulation_steps = 5

# MODEL ARCHITECTURE
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0
bias = False

# Positional / init extras
use_rope = True
rope_base = 10000.0
init_method = "gpt2"
init_value = 0.006

# OPTIMIZATION
optimizer_name = "fogo"               # 'adam' | 'muon' | 'fogo'
beta1 = 0.9
beta2 = 0.95

# TRAINING LENGTH
max_iters = 100000

# LR SCHEDULER
warmup_iters = 2000
min_lr = 6e-5
learning_rate = 6e-4
weight_decay = 1e-1
grad_clip = 1.0

# SYSTEM / DISTRIBUTED / PRECISION
backend = "nccl"                         # DDP backend
device = "cuda"                          # 'cpu' | 'cuda[:id]' | 'mps'
dtype = "bfloat16"                       # 'float32' | 'bfloat16' | 'float16'
compile = True                           # torch.compile

# Config loading utilities

config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]

for arg in sys.argv[1:]:
    if '=' not in arg:
        assert not arg.startswith('--')
        config_file = arg
        print(f"Overriding config with {config_file}:")
        with open(config_file) as f:
            print(f.read())
        exec(open(config_file).read())
    else:
        assert arg.startswith('--')
        key, val = arg.split('=')
        key = key[2:]
        if key in globals():
            try:
                attempt = literal_eval(val)
            except (SyntaxError, ValueError):
                attempt = val
            assert type(attempt) == type(globals()[key])
            print(f"Overriding: {key} = {attempt}")
            globals()[key] = attempt
        else:
            raise ValueError(f"Unknown config key: {key}")
        
config = {k: globals()[k] for k in config_keys}

out_dir = out_dir + '/' + optimizer_name

# -----------------------------------------------------------------------------
# HELPER

def _fmt_val(x):
    if isinstance(x, float):
        return f"{x:g}".replace("+", "")
    return str(x)

def _sanitize_name(s: str) -> str:
    keep = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.=")
    s = "".join(c if c in keep else "-" for c in s)
    while "--" in s:
        s = s.replace("--", "-")
    return s.strip("-")

def _build_wandb_name(cfg):
    cfg_name = os.path.splitext(os.path.basename(globals().get("config_file", "inline")))[0]
    name = (
        f"{cfg_name}-"
        f"{cfg['optimizer_name']}-"
        f"lr{_fmt_val(cfg['learning_rate'])}-"
        f"wd{_fmt_val(cfg['weight_decay'])}-"
        f"bs{cfg['batch_size']}-"
        f"gas{cfg['gradient_accumulation_steps']}-"
        f"blk{cfg['block_size']}-"
        f"it{cfg['max_iters']}"
    )
    return _sanitize_name(name)

# --------------------------------------------------------------------------
# Checkpoint save/load helpers
# --------------------------------------------------------------------------

def _save_checkpoint(path, raw_model, optimizer_list, model_args, iter_num, best_val_loss, config):
    """Save a checkpoint that can be reliably resumed."""
    checkpoint = {
        'model': raw_model.state_dict(),
        'optimizers': [opt.state_dict() for opt in optimizer_list],
        'model_args': model_args,
        'iter_num': iter_num,
        'best_val_loss': best_val_loss,
        'config': config,
    }
    # Write to a temp file first, then rename — atomic on most filesystems
    tmp_path = path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)
    print(f"checkpoint saved → {path}  (iter {iter_num})")


def _load_checkpoint(path, optimizer_list):
    """Load optimizer states from a checkpoint. Returns (iter_num, best_val_loss)."""
    checkpoint = torch.load(path, map_location="cpu")
    saved_states = checkpoint.get('optimizers', [])
    for i, opt in enumerate(optimizer_list):
        if i < len(saved_states):
            try:
                opt.load_state_dict(saved_states[i])
                print(f"  optimizer {i} state restored")
            except Exception as e:
                print(f"  [warn] optimizer {i} state load failed: {e}")
    return checkpoint['iter_num'], checkpoint['best_val_loss']

# DDP init & device

ddp = int(os.environ.get('RANK', -1)) != -1
ddp_world_size = int(os.environ.get('WORLD_SIZE', 1))

if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    device = f"cuda:{ddp_local_rank}"
    torch.cuda.set_device(device)
    master_process = (ddp_rank == 0)
    seed_offset = ddp_rank
    print(f'Using ddp with {gradient_accumulation_steps}')

else:
    master_process = True
    seed_offset = 0
    # single process: use a config with gradient_accumulation_steps = 8 (e.g. config/small_fogo_1gpu.py)
    # to keep the paper's 480 sequences per step (60 x 2 accumulation x 4 GPUs)

    print(f'Not using ddp with {gradient_accumulation_steps}')

wandb_run_name = _build_wandb_name(config)

job_id = (
    os.environ.get("PBS_JOBID")
    or os.environ.get("SLURM_JOB_ID")
    or time.strftime("%Y%m%d_%H%M%S")
)
wandb_run_id = _sanitize_name(f"{wandb_run_name}-{job_id}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)
    
# Randomness & matmul modes
torch.manual_seed(5000 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.autocast(device_type=device_type, dtype=ptdtype)

# Data loader (memmap)
data_dir = data_path
train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# Model init
iter_num = 0
best_val_loss = 1e9

# Vocab size from meta if present
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None

if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout, use_rope=use_rope, rope_base=rope_base,
                  init_method = init_method, init_value = init_value)

if init_from == 'scratch':
    print("Initializing a new model from scratch")
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)

elif init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size',
               'use_rope', 'rope_base', 'init_method', 'init_value']:
        model_args[k] = checkpoint_model_args[k]

    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']

elif init_from.startswith('gpt2'):
    print(f"Initializing from OpenAI GPT-2 weights: {init_from}")
    override_args = dict(dropout=dropout)
    model = GPT.from_pretrained(init_from, override_args)
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size',
               'use_rope', 'rope_base', 'init_method', 'init_value']:
        model_args[k] = getattr(model.config, k)

# Crop block size if needed
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size

model.to(device)
raw_model = model

# AMP scaler (only for float16)
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# Optimizers
params = list(model.parameters())
result = model.configure_optimizers(
    optimizer_name, weight_decay, learning_rate, (beta1, beta2), device_type
)
optimizer_list = result if isinstance(result, list) else [result]

# Resume: load optimizer states
if init_from == 'resume' and 'optimizers' in checkpoint:
    saved_states = checkpoint['optimizers']
    for i, opt in enumerate(optimizer_list):
        if i < len(saved_states):
            try:
                opt.load_state_dict(saved_states[i])
            except Exception as e:
                print(f"[warn] optimizer {i} state load failed: {e}")
    del state_dict, checkpoint

# Compile (PyTorch 2.0)
if compile:
    print("compiling the model... (takes a ~minute)")
    model = torch.compile(model)

# DDP wrap
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])
    raw_model = model.module

# Evaluation helper
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# LR scheduler
def get_lr(it):
    # warmup-stable
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    else:
        return learning_rate

# WandB
if wandb_log and master_process:
    try:
        import wandb
        wandb.init(project=wandb_project, name=wandb_run_name, config=config, id=wandb_run_id)
    except Exception as e:
        print(f"[W&B] init failed: {e}")
        wandb_log = False

# Training loop
X, Y = get_batch('train')
t0 = time.time()
local_iter_num = 0
running_mfu = -1.0
clip_time = 0

while True:
    # Set LR
    lr = get_lr(iter_num)
    for opt in optimizer_list:
        for param_group in opt.param_groups:
            param_group['lr'] = lr

    # Eval + checkpoint
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu * 100,
            }, step=iter_num)

        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                _save_checkpoint(
                    os.path.join(out_dir, 'ckpt.pt'),
                    raw_model, optimizer_list, model_args,
                    iter_num, best_val_loss, config,
                )

        # Periodic numbered checkpoint every 10× eval_interval
        if iter_num % (eval_interval * 20) == 0 and iter_num > 0:
            _save_checkpoint(
                os.path.join(out_dir, f'ckpt_{iter_num}.pt'),
                raw_model, optimizer_list, model_args,
                iter_num, best_val_loss, config,
            )

    if iter_num == 0 and eval_only:
        break

    # Forward/backward with gradient accumulation
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)

        with ctx:
            logits, loss = model(X, Y)
        
        X, Y = get_batch('train')
        scaler.scale(loss).backward()

    # Gradient clipping
    if grad_clip != 0.0:
        for opt in optimizer_list:
            scaler.unscale_(opt)
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if total_norm.item() > grad_clip:
            clip_time += 1
    
    # Step + zero grad
    for opt in optimizer_list:
        scaler.step(opt)
    scaler.update()
    for opt in optimizer_list:
        opt.zero_grad(set_to_none=True)

    # Timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1

    if iter_num % log_interval == 0 and master_process:
        lossf = loss.item()
        if local_iter_num >= 5:
            try:
                mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
                running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
            except Exception:
                pass

        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")

        if wandb_log:
            log_data = {
                "iter": iter_num,
                "train/loss": lossf,
                "lr": lr,
                "train/clip_rate": clip_time / (iter_num + 1),
                "mfu": running_mfu * 100.0,
            }
            wandb.log(log_data, step=iter_num)

    iter_num += 1
    local_iter_num += 1

    # Termination — save final checkpoint before exiting
    if iter_num > max_iters:
        break

# ──────────────────────────────────────────────────────────────────────────────
# FINAL CHECKPOINT — always saved at last iteration so training can resume
# ──────────────────────────────────────────────────────────────────────────────
if master_process:
    print(f"\nTraining finished at iter {iter_num}. Saving final checkpoint...")
    _save_checkpoint(
        os.path.join(out_dir, 'ckpt.pt'),
        raw_model, optimizer_list, model_args,
        iter_num, best_val_loss, config,
    )
    _save_checkpoint(
        os.path.join(out_dir, f'ckpt_final_{iter_num}.pt'),
        raw_model, optimizer_list, model_args,
        iter_num, best_val_loss, config,
    )
    print(f"Final checkpoints saved to {out_dir}/")

if ddp:
    destroy_process_group()