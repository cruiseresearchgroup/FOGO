#!/bin/bash
# Continual VQA v2 (10 reasoning-type tasks) with LLaVA-1.5-7B + MoE-LoRA (paper Table 2).
# Tasks are trained in order; every task starts from the previous task's LoRA checkpoint
# and, for FOGO, from its saved codebooks (fogo_codebooks.pt).
#
#   bash scripts/LoraMoE/Train/Train.sh                   # FOGO
#   OPTIMIZER=muon  bash scripts/LoraMoE/Train/Train.sh   # Muon baseline
#   OPTIMIZER=adamw bash scripts/LoraMoE/Train/Train.sh   # AdamW baseline
#
# Checkpoints go to ./checkpoints/CL4VQA/<task>-<RUN_TAG>/ (RUN_TAG defaults to the optimizer).
set -e
OPTIMIZER="${OPTIMIZER:-fogo}"
case "$OPTIMIZER" in
  fogo)  export USE_FOGO_OPTIMIZER=1; export USE_MUON_OPTIMIZER=0 ;;
  muon)  export USE_FOGO_OPTIMIZER=0; export USE_MUON_OPTIMIZER=1 ;;
  adamw) export USE_FOGO_OPTIMIZER=0; export USE_MUON_OPTIMIZER=0 ;;
  *) echo "OPTIMIZER must be fogo | muon | adamw"; exit 1 ;;
esac
export RUN_TAG="${RUN_TAG:-$OPTIMIZER}"

bash ./scripts/LoraMoE/Train/1_recognition-TS.sh
bash ./scripts/LoraMoE/Train/2_location-TS.sh
bash ./scripts/LoraMoE/Train/3_judge-TS.sh
bash ./scripts/LoraMoE/Train/4_commonsense-TS.sh
bash ./scripts/LoraMoE/Train/5_count-TS.sh
bash ./scripts/LoraMoE/Train/6_action-TS.sh
bash ./scripts/LoraMoE/Train/7_color-TS.sh
bash ./scripts/LoraMoE/Train/8_type-TS.sh
bash ./scripts/LoraMoE/Train/9_subcategory-TS.sh
bash ./scripts/LoraMoE/Train/10_causal-TS.sh
