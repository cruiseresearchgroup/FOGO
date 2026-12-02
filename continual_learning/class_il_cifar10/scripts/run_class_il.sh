#!/bin/bash
# Class-IL CIFAR-10 with DER++ as the base method; only the optimizer changes (paper Fig. 3, Table 10).
# ResNet-18 from scratch, 5 tasks x 2 classes, 20 epochs/task, lr 2e-3, batch 128, clip 2.0,
# DER++ buffer 200, replay batch 16, alpha 0.25, beta 0.25. Five seeds.
# Every optimizer is combined with the same DER++ replay. To measure the optimizer alone, use the
# Task-IL setting in continual_learning/task_il_cifar100 (no replay).
#
#   bash scripts/run_class_il.sh                                   # full FOGO, seeds 1-5
#   OPTIMIZERS="fogo_min_lt" bash scripts/run_class_il.sh          # lighter version of FOGO
#   OPTIMIZERS="adam muon upgd" bash scripts/run_class_il.sh       # baselines
#   TASK_ORDER=order1 OPTIMIZERS="fogo adam muon upgd" bash scripts/run_class_il.sh   # another class order
#
# Optimizers: fogo (full FOGO) | fogo_min_lt | fogo_min | adam | muon | upgd
set -uo pipefail
cd "$(dirname "$0")/.."
DEVICE="${DEVICE:-cuda:0}"
WANDB="${WANDB:-0}"; [ "$WANDB" = "1" ] && WANDB_ARGS="" || WANDB_ARGS="--disable-wandb"   # WANDB=1 to log to W&B
SEEDS="${SEEDS:-1 2 3 4 5}"
OPTIMIZERS="${OPTIMIZERS:-fogo}"
TASK_ORDER="${TASK_ORDER:-main}"
LOGDIR="${LOGDIR:-logs/${TASK_ORDER}}"; mkdir -p "$LOGDIR"

for opt in $OPTIMIZERS; do
  for seed in $SEEDS; do
    log="$LOGDIR/${opt}_seed${seed}.log"
    echo "=== $opt seed=$seed order=$TASK_ORDER -> $log"
    python -u train.py --seed "$seed" --optimizer "$opt" --task-order "$TASK_ORDER" \
      --device "$DEVICE" $WANDB_ARGS ${EXTRA_ARGS:-} 2>&1 | tee "$log"
  done
done
python summarize.py "$LOGDIR"/*.log
