#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CKPT="${CKPT:-$SCRIPT_DIR/../utils/modelzoo/Qwen3.5-9B}"
DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/ERQA}"
MODE="${MODE:-all}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_TOKENS="${MAX_TOKENS:-64}"
MAX_SAMPLES="${MAX_SAMPLES:--1}"
START_INDEX="${START_INDEX:-0}"
SEED="${SEED:-0}"

case "$MODE" in all|infer|score) ;; *) echo "MODE must be all, infer, or score: $MODE" >&2; exit 1 ;; esac
[[ -d "$CKPT" ]] || { echo "Checkpoint directory does not exist: $CKPT" >&2; exit 1; }
[[ -f "$DATA_ROOT/data/erqa.tfrecord" ]] || { echo "ERQA data is missing. Run ./ERQA/download_data.sh first." >&2; exit 1; }
python evaluation/erqa_eval.py validate --data-root "$DATA_ROOT" --require-official --output "$DATA_ROOT/manifest.json" >/dev/null

CKPT="$(realpath "$CKPT")"
DATA_ROOT="$(realpath "$DATA_ROOT")"
CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
PROFILE="erqa-official-prompt-nonthinking"
SPEC="dataset=ERQA revision=5bba488252c5b345a43335bfb9239b6bf12bd91c start=${START_INDEX} max_samples=${MAX_SAMPLES} prompt=official-unchanged mode=non-thinking temperature=0 max_tokens=${MAX_TOKENS} max_model_len=${MAX_MODEL_LEN} max_images=16 seed=${SEED} parse=official-exact metric=accuracy"
RUN_NAME="${RUN_NAME:-${CKPT_NAME}-${CKPT_HASH}-${PROFILE}}"
[[ "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Invalid RUN_NAME: $RUN_NAME" >&2; exit 1; }
RESULT_DIR="evaluation/results/$RUN_NAME"
mkdir -p "$RESULT_DIR"

for pair in "checkpoint.path:$CKPT" "sampling.args:$SPEC"; do
    file="$RESULT_DIR/${pair%%:*}"
    value="${pair#*:}"
    if [[ -f "$file" && "$(<"$file")" != "$value" ]]; then
        echo "Refusing to resume $RUN_NAME with different checkpoint or sampling settings." >&2
        exit 1
    fi
    [[ -f "$file" ]] || printf '%s\n' "$value" >"$file"
done

if [[ "$MODE" == "all" || "$MODE" == "infer" ]]; then
    python evaluation/erqa_eval.py infer \
        --model-path "$CKPT" --data-root "$DATA_ROOT" \
        --output "$RESULT_DIR/erqa_predictions.json" \
        --start-index "$START_INDEX" --max-samples "$MAX_SAMPLES" \
        --disable-thinking --temperature 0 --max-tokens "$MAX_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" --max-images-per-prompt 16 \
        --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --batch-size "$BATCH_SIZE" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --seed "$SEED" --resume
fi

if [[ "$MODE" == "all" || "$MODE" == "score" ]]; then
    python evaluation/erqa_eval.py score \
        --data-root "$DATA_ROOT" --parse-mode official \
        --predictions "$RESULT_DIR/erqa_predictions.json" \
        --output "$RESULT_DIR/erqa_scored.json" \
        --metrics "$RESULT_DIR/erqa_metrics.json" --overwrite
fi
