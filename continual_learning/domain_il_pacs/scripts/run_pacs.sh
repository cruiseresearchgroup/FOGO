#!/bin/bash
# Domain-IL on PACS (paper Table 1 and Table 4).
# ImageNet-pretrained ResNet-18 with frozen BN statistics, 4 domain tasks, 7 shared classes,
# 15 epochs/task, lr 5e-5, batch 32, grad clip 1.0. Three domain orders x two seeds.
#
#   PACS_ROOT=/path/to/PACS bash scripts/run_pacs.sh                         # FOGO, no replay
#   PACS_ROOT=... METHODS="adam muon cbp fire fogo" bash scripts/run_pacs.sh  # Table 1, replay-free
#   PACS_ROOT=... CL=er    METHODS="adam muon cbp fire fogo" bash scripts/run_pacs.sh   # Table 1, with ER
#   PACS_ROOT=... CL=ewc   METHODS="adam muon cbp fire fogo" bash scripts/run_pacs.sh   # Table 4, EWC
#   PACS_ROOT=... CL=derpp METHODS="adam muon cbp fire fogo" bash scripts/run_pacs.sh   # Table 4, DER++
#
# FOGO picks its hyperparameter profile from the domain order and the CL method (fogo_config.py).
set -uo pipefail
cd "$(dirname "$0")/.."
PACS_ROOT="${PACS_ROOT:-./data/PACS}"
DEVICE="${DEVICE:-cuda:0}"
WANDB="${WANDB:-0}"; [ "$WANDB" = "1" ] && WANDB_ARGS="" || WANDB_ARGS="--disable-wandb true"   # WANDB=1 to log to W&B
SEEDS="${SEEDS:-0 1}"
ORDERS="${ORDERS:-0 1 2}"
METHODS="${METHODS:-fogo}"
CL="${CL:-none}"
LOGDIR="${LOGDIR:-logs/${CL}}"; mkdir -p "$LOGDIR"

COMMON="--benchmark domain_incremental --task PACS --model RESNET18_PACS --pretrained true \
  --pacs-root ${PACS_ROOT} --lr 5e-5 --n-epochs 15 --batch-size 32"

case "$CL" in
  none)  CL_ARGS="" ;;
  er)    CL_ARGS="--er-enable true --er-buffer-size 100 --er-replay-batch-size 32 --er-alpha 1.0" ;;
  ewc)   CL_ARGS="--ewc-enable true --ewc-lambda 5000 --ewc-mode online --ewc-n-samples 1024" ;;
  derpp) CL_ARGS="--der-plus-plus-enable true --der-plus-plus-buffer-size 100 --der-plus-plus-replay-batch-size 32 --der-plus-plus-alpha 0.1 --der-plus-plus-beta 0.5" ;;
  *) echo "unknown CL=$CL (none | er | ewc | derpp)"; exit 1 ;;
esac

method_args () {
  case "$1" in
    adam) echo "--optimizer adam" ;;
    muon) echo "--optimizer muon" ;;
    cbp)  echo "--optimizer adam --cbp-enable true" ;;
    fire) echo "--optimizer adam --fire-enable true" ;;
    fogo) echo "--optimizer fogo" ;;
    *) echo "unknown method $1" >&2; exit 1 ;;
  esac
}

for m in $METHODS; do
  for seed in $SEEDS; do
    for order in $ORDERS; do
      log="$LOGDIR/${m}_order${order}_seed${seed}.log"
      echo "=== $m + CL=$CL order=$order seed=$seed -> $log"
      python -u train.py $COMMON $(method_args "$m") $CL_ARGS \
        --order-idx "$order" --seed "$seed" --device "$DEVICE" $WANDB_ARGS ${EXTRA_ARGS:-} 2>&1 | tee "$log"
    done
  done
done
python summarize.py "$LOGDIR"/*.log
