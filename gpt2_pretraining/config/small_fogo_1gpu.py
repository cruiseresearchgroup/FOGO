# GPT-2 Small (125M) on OpenWebText, FOGO, single-GPU version of small_fogo.py.
# 1 GPU (python models/train_openweb.py ...): 60 sequences x 8 accumulation steps = 480 sequences of 1024 tokens per step,
# 100K steps (about 49.2B tokens), lr 6e-4 with 2K warmup steps then constant, weight decay 0.1.
wandb_log = False            # set True to log to Weights & Biases
wandb_project = 'gpt2-fogo'

batch_size = 60
block_size = 1024
gradient_accumulation_steps = 8

# GPT-2 Small
n_layer = 12
n_head = 12
n_embd = 768

max_iters = 100000

# optimizer
optimizer_name = 'fogo'
learning_rate = 6e-4
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95

min_lr = 6e-5
