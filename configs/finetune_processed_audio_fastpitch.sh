#!/usr/bin/env bash
set -euo pipefail

DATASET_PATH="${DATASET_PATH:-/home/samir/Samir_Works/processed_audio}"
OUTPUT_PATH="${OUTPUT_PATH:-output/ne_processed_audio_fastpitch}"
PRETRAINED_CHECKPOINT_PATH="${PRETRAINED_CHECKPOINT_PATH:-}"
CONTINUE_PATH="${CONTINUE_PATH:-}"
RESTORE_PATH="${RESTORE_PATH:-}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
WANDB_MODE="${WANDB_MODE:-offline}"
PYTHON_BIN="${PYTHON_BIN:-/home/samir/Samir_Works/.venv310/bin/python}"

export CUDA_VISIBLE_DEVICES
export WANDB_MODE

cmd=(
    "$PYTHON_BIN" main.py
    --dataset_name processed_audio
    --language ne
    --dataset_path "$DATASET_PATH"
    --processed_audio_rate 22050Hz
    --processed_audio_transcription_rate 16000Hz
    --audio_sample_rate 22050
    --speaker all
    --max_audio_len 441000
    --max_text_len 400
    --audio_config without_norm
    --model fastpitch
    --hidden_channels 512
    --use_speaker_embedding t
    --use_d_vector_file f
    --use_speaker_encoder_as_loss f
    --use_ssim_loss f
    --use_aligner t
    --use_separate_optimizers f
    --use_pre_computed_alignments f
    --batch_size 4
    --batch_size_eval 4
    --batch_group_size 0
    --grad_accum_steps 2
    --epochs 1000
    --aligner_epochs 1000
    --lr 0.00005
    --lr_scheduler NoamLR
    --lr_scheduler_warmup_steps 4000
    --lr_scheduler_step_size 500
    --lr_scheduler_gamma 0.1
    --lr_scheduler_threshold_step 500
    --num_workers 0
    --num_workers_eval 0
    --output_path "$OUTPUT_PATH"
    --save_step 1000
    --save_n_checkpoints 10
    --save_all_best true
    --save_best_after 1000
    --mixed_precision false
    --use_ddp false
    "$@"
)

if [[ -n "$CONTINUE_PATH" ]]; then
    cmd+=(--continue_path "$CONTINUE_PATH")
elif [[ -n "$RESTORE_PATH" ]]; then
    cmd+=(--restore_path "$RESTORE_PATH")
elif [[ -n "$PRETRAINED_CHECKPOINT_PATH" ]]; then
    cmd+=(--pretrained_checkpoint_path "$PRETRAINED_CHECKPOINT_PATH")
fi

"${cmd[@]}"
