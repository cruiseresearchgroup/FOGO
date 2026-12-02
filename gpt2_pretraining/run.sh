#!/bin/bash
# GPT-2 Small pretraining on OpenWebText (paper Fig. 4).
#   python data/openwebtext/prepare.py          # once: writes data/openwebtext-bin/{train,val}.bin
#   bash run.sh                                 # FOGO on 4 GPUs
#   OPT=muon bash run.sh ; OPT=adamw bash run.sh
#   NGPUS=1 bash run.sh                         # FOGO on one GPU (same tokens per step, slower)
set -e
cd "$(dirname "$0")"
OPT="${OPT:-fogo}"
NGPUS="${NGPUS:-4}"
if [ "$NGPUS" = "1" ]; then
  [ "$OPT" = "fogo" ] || { echo "single-GPU config is provided for FOGO only; set gradient_accumulation_steps = 8 in config/small_${OPT}.py"; exit 1; }
  python models/train_openweb.py config/small_fogo_1gpu.py ${EXTRA_ARGS:-}
else
  torchrun --standalone --nproc_per_node="$NGPUS" models/train_openweb.py config/small_${OPT}.py ${EXTRA_ARGS:-}
fi
