#!/bin/bash
# Evaluate the final checkpoint (after the 10th task) on the test split of every task.
#   RUN_TAG=fogo bash scripts/LoraMoE/Eval/Eval_all.sh
# Each script also accepts a stage name and a checkpoint path, e.g. to evaluate a task
# right after it was learned (needed for forgetting):
#   bash scripts/LoraMoE/Eval/1_eval_recognition.sh AfterTask1 ./checkpoints/CL4VQA/recognition-fogo/llava-1.5-7b-lora
export RUN_TAG="${RUN_TAG:-fogo}"

bash ./scripts/LoraMoE/Eval/1_eval_recognition.sh
bash ./scripts/LoraMoE/Eval/2_eval_location.sh
bash ./scripts/LoraMoE/Eval/3_eval_judge.sh
bash ./scripts/LoraMoE/Eval/4_eval_commonsense.sh
bash ./scripts/LoraMoE/Eval/5_eval_count.sh
bash ./scripts/LoraMoE/Eval/6_eval_action.sh
bash ./scripts/LoraMoE/Eval/7_eval_color.sh
bash ./scripts/LoraMoE/Eval/8_eval_type.sh
bash ./scripts/LoraMoE/Eval/9_eval_subcategory.sh
bash ./scripts/LoraMoE/Eval/10_eval_causal.sh
