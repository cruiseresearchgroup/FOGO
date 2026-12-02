#!/bin/bash
RUN_TAG="${RUN_TAG:-fogo}"   # tag of the checkpoint folders (one per optimizer)

################## VICUNA ##################
PROMPT_VERSION=v1
MODEL_VERSION="vicuna-7b-v1.5"
################## VICUNA ##################


################## LLaMA-2 ##################
# PROMPT_VERSION="llava_llama_2"
# MODEL_VERSION="Llama-2-7b-chat-hf"
################## LLaMA-2 ##################

torchrun --nproc_per_node=2 --master_port 29605 llava/train/train_mem_MOE.py \
    --lora_enable True --lora_r 16 --lora_alpha 16 --mm_projector_lr 2e-5 \
    --expert_num 4 \
    --model_name_or_path /path/to/models/vicuna-7b-v1.5 \
    --previous_task_model_path ./checkpoints/CL4VQA/recognition-${RUN_TAG}/llava-1.5-7b-lora \
    --fogo_codebook_path ./checkpoints/CL4VQA/recognition-${RUN_TAG}/llava-1.5-7b-lora/fogo_codebooks.pt \
    --version $PROMPT_VERSION \
    --data_path /path/to/CL4VQA/train/train_q_location.json \
    --image_folder /path/to/ \
    --vision_tower /path/to/CL-MoE/CLMoE/clip-vit-large-patch14-336 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir ./checkpoints/CL4VQA/location-${RUN_TAG}/llava-1.5-7b-lora \
    --num_train_epochs 1 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 50000 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to wandb \
    --run_name location-${RUN_TAG} \
    --lora_target_modules gate_proj up_proj down_proj
