#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/home/samir/Samir_Works/Indic-TTS"
RUN_DIR="${RUN_DIR:-$REPO_DIR/output/ne_processed_audio_fastpitch/ne_fastpitch_processed_audio_all_None-April-09-2026_03+38PM-ad2461c}"
DATASET_PATH="${DATASET_PATH:-/home/samir/Samir_Works/processed_audio}"
PYTHON_BIN="${PYTHON_BIN:-/home/samir/Samir_Works/.venv310/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
WANDB_MODE="${WANDB_MODE:-offline}"

# Conservative defaults for a GB10 box when resuming FastPitch.
# Increase only after checking `nvidia-smi` and system memory usage.
BATCH_SIZE="${BATCH_SIZE:-2}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}"
NUM_WORKERS="${NUM_WORKERS:-2}"
NUM_WORKERS_EVAL="${NUM_WORKERS_EVAL:-2}"

LOG_DIR="${LOG_DIR:-$REPO_DIR/logs}"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_FILE:-$LOG_DIR/resume_ne_finetune_${TIMESTAMP}.log}"
PID_FILE="${PID_FILE:-$LOG_DIR/resume_ne_finetune.pid}"

cd "$REPO_DIR"

nohup env \
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
    WANDB_MODE="$WANDB_MODE" \
    DATASET_PATH="$DATASET_PATH" \
    CONTINUE_PATH="$RUN_DIR" \
    PYTHON_BIN="$PYTHON_BIN" \
    bash configs/finetune_processed_audio_fastpitch.sh \
    --batch_size "$BATCH_SIZE" \
    --batch_size_eval "$EVAL_BATCH_SIZE" \
    --grad_accum_steps "$GRAD_ACCUM_STEPS" \
    --num_workers "$NUM_WORKERS" \
    --num_workers_eval "$NUM_WORKERS_EVAL" \
    >"$LOG_FILE" 2>&1 &

echo $! | tee "$PID_FILE"
echo "Started resume fine-tune in background."
echo "PID: $(cat "$PID_FILE")"
echo "Log: $LOG_FILE"
echo "Run dir: $RUN_DIR"
