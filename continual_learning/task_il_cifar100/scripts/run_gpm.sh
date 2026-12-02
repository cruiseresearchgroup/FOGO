#!/bin/bash
# GPM baseline on Task-IL CIFAR-100 (paper Table 7), same protocol as scripts/run_fogo.sh.
# GPM follows its official code: lr 1e-2, energy threshold 0.97 + 0.003 * task.
#
#   bash scripts/run_gpm.sh
#
# Expected (paper, 4 seeds): AP 70.67 +- 0.46, basis memory 12.9 MB.
# Reference logs of the paper runs: reference_logs/gpm_seed{0..3}.log
set -uo pipefail
cd "$(dirname "$0")/.."
DEVICE="${DEVICE:-cuda:0}"
WANDB="${WANDB:-0}"; [ "$WANDB" = "1" ] && WANDB_ARGS="" || WANDB_ARGS="--disable-wandb"   # WANDB=1 to log to W&B
SEEDS="${SEEDS:-0 1 2 3}"
LOGDIR="${LOGDIR:-logs}"; mkdir -p "$LOGDIR"

PROTOCOL="--benchmark class_incremental --task CIFAR100 --model ALEXNET \
  --n-epochs 200 --batch-size 64 \
  --task-il-train True --gpm-schedule True --pc-valid 0.05 \
  --lr-patience 6 --lr-factor 2 --lr-min 1e-5 \
  --no-aug True --freeze-norm True --derpp-enable False"

for seed in $SEEDS; do
  log="$LOGDIR/gpm_seed${seed}.log"
  echo "=== GPM seed=$seed -> $log"
  python -u train.py --seed "$seed" --device "$DEVICE" $PROTOCOL --optimizer gpm --lr 0.01 $WANDB_ARGS ${EXTRA_ARGS:-} 2>&1 | tee "$log"
done
python summarize.py "$LOGDIR"/gpm_seed*.log
