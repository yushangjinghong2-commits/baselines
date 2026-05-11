#!/usr/bin/env bash
set -euo pipefail

# LoRA instruction tuning for PFUD_no_structure converted by:
#   python prepare_pfud_no_structure.py --input /path/to/PFUD_no_structure.json

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export WANDB_PROJECT="${WANDB_PROJECT:-prollama-pfud-instruction-tuning}"

pretrained_model="${PRETRAINED_MODEL:-../../hf_models/ProLLaMA_Stage_1}"
dataset_dir="${DATASET_DIR:-./instruction_tuning_dataset_pfud/train}"
output_dir="${OUTPUT_DIR:-./outputs/pfud_lora}"
deepspeed_config_file="${DEEPSPEED_CONFIG:-ds_zero2_no_offload.json}"

extra_args=()
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    extra_args+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
else
    extra_args+=(--overwrite_output_dir)
fi

torchrun --nproc_per_node "${NPROC_PER_NODE:-2}" instruction_tune.py \
    --deepspeed "${deepspeed_config_file}" \
    --model_name_or_path "${pretrained_model}" \
    --tokenizer_name_or_path "${pretrained_model}" \
    --dataset_dir "${dataset_dir}" \
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-16}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-4}" \
    --do_train \
    --seed 42 \
    --bf16 \
    --num_train_epochs "${NUM_TRAIN_EPOCHS:-2}" \
    --lr_scheduler_type cosine \
    --learning_rate "${LEARNING_RATE:-5e-5}" \
    --warmup_ratio 0.03 \
    --weight_decay 0 \
    --logging_strategy steps \
    --logging_steps 5 \
    --save_strategy steps \
    --save_total_limit "${SAVE_TOTAL_LIMIT:-2}" \
    --save_steps "${SAVE_STEPS:-4000}" \
    --preprocessing_num_workers "${PREPROCESSING_NUM_WORKERS:-16}" \
    --max_seq_length "${MAX_SEQ_LENGTH:-1024}" \
    --output_dir "${output_dir}" \
    --ddp_timeout 30000 \
    --logging_first_step True \
    --lora_rank "${LORA_RANK:-64}" \
    --lora_alpha "${LORA_ALPHA:-128}" \
    --trainable q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj \
    --lora_dropout 0.05 \
    --torch_dtype float16 \
    --load_in_kbits 16 \
    --save_safetensors False \
    --ddp_find_unused_parameters False \
    --gradient_checkpointing \
    --merge_when_finished True \
    "${extra_args[@]}"
