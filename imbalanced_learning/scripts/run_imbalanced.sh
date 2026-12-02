#!/bin/bash
# Class-imbalanced learning (paper Sec. 5.1 / Fig. 2 for CIFAR-10, App. F.1 / Table 3 for CIFAR-100).
# ResNet-18 from scratch, 50 epochs, batch 128. Rare classes keep 10% of their training images:
#   CIFAR-10 : classes 4-8 rare (ten seeds in the paper)
#   CIFAR-100: classes 50-99 rare (five seeds in the paper)
# lr 1e-3 for Adam and FOGO, 1e-2 for Muon.
#
#   bash scripts/run_imbalanced.sh                                   # CIFAR-10, adam muon fogo
#   TASK=CIFAR100 bash scripts/run_imbalanced.sh                     # CIFAR-100 (seeds 1-5)
#   OPTIMIZERS=fogo EXTRA_ARGS="--fogo-xi 0" bash scripts/run_imbalanced.sh   # FOGO w/o fast-slow fusion
set -uo pipefail
cd "$(dirname "$0")/.."
TASK="${TASK:-CIFAR10}"
DEVICE="${DEVICE:-cuda:0}"
WANDB="${WANDB:-0}"; [ "$WANDB" = "1" ] && WANDB_ARGS="" || WANDB_ARGS="--disable-wandb true"   # WANDB=1 to log to W&B
if [ "$TASK" = "CIFAR100" ]; then DEFAULT_SEEDS="1 2 3 4 5"; else DEFAULT_SEEDS="0 1 2 3 4 5 6 7 8 9"; fi
SEEDS="${SEEDS:-$DEFAULT_SEEDS}"
OPTIMIZERS="${OPTIMIZERS:-adam muon fogo}"
LOGDIR="${LOGDIR:-logs/${TASK}}"; mkdir -p "$LOGDIR"

for opt in $OPTIMIZERS; do
  case "$opt" in
    adam) args="--optimizer adam --lr 1e-3" ;;
    muon) args="--optimizer muon --lr 1e-2" ;;
    fogo) args="--optimizer fogo --lr 1e-3" ;;
    *) echo "unknown optimizer $opt (adam | muon | fogo)"; exit 1 ;;
  esac
  for seed in $SEEDS; do
    log="$LOGDIR/${opt}_seed${seed}.log"
    echo "=== $TASK $opt seed=$seed -> $log"
    python -u train.py --task "$TASK" --model RESNET18 \
      --benchmark toy_imbalanced --split-strategy class_rare --rare-ratio 0.1 \
      --n-epochs 50 --batch-size 128 --seed "$seed" --device "$DEVICE" \
      $args $WANDB_ARGS ${EXTRA_ARGS:-} 2>&1 | tee "$log"
  done
done
python summarize.py "$LOGDIR"/*.log
