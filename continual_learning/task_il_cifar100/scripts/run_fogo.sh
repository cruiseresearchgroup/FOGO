#!/bin/bash
# Task-IL CIFAR-100 under the official GPM protocol (paper Table 7).
# FOGO with second-order long-term memory, no random projection (d = n).
#
#   bash scripts/run_fogo.sh                       # seeds 0-3 on cuda:0
#   DEVICE=cuda:1 SEEDS="0 1" bash scripts/run_fogo.sh
#
# Expected (paper, 4 seeds): AP 72.05 +- 1.33, memory 11.7 MB basis + 1.8 MB codebook.
# Reference logs of the paper runs: reference_logs/fogo_seed{0..3}.log
set -uo pipefail
cd "$(dirname "$0")/.."
DEVICE="${DEVICE:-cuda:0}"
WANDB="${WANDB:-0}"; [ "$WANDB" = "1" ] && WANDB_ARGS="" || WANDB_ARGS="--disable-wandb"   # WANDB=1 to log to W&B
SEEDS="${SEEDS:-0 1 2 3}"
LOGDIR="${LOGDIR:-logs}"; mkdir -p "$LOGDIR"

# GPM protocol: AlexNet-5, 10 tasks x 10 classes, task-specific heads, task id at test time,
# up to 200 epochs/task, batch 64, no augmentation, lr 1e-3 halved after 6 epochs without
# validation improvement (5% held out) down to 1e-5, BN affine frozen after task 1.
PROTOCOL="--benchmark class_incremental --task CIFAR100 --model ALEXNET \
  --n-epochs 200 --batch-size 64 \
  --task-il-train True --gpm-schedule True --pc-valid 0.05 \
  --lr-patience 6 --lr-factor 2 --lr-min 1e-5 \
  --no-aug True --freeze-norm True --derpp-enable False"

# FOGO, second-order memory (App. E.2.2): rho = 0.9, lifetime cap n/2, update scale 0.02 (head 0.01).
FOGO="--optimizer fogo --lr 0.001 --head-update-scale 0.01 \
  --fogo update_scale=0.02 \
  --fogo lt_grad_cov=True --fogo lt_act_decay=0.9 \
  --fogo frozen_budget_ratio=0.5"

for seed in $SEEDS; do
  log="$LOGDIR/fogo_seed${seed}.log"
  echo "=== FOGO seed=$seed -> $log"
  python -u train.py --seed "$seed" --device "$DEVICE" $PROTOCOL $FOGO $WANDB_ARGS ${EXTRA_ARGS:-} 2>&1 | tee "$log"
done
python summarize.py "$LOGDIR"/fogo_seed*.log
