#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CKPT="${CKPT:-$SCRIPT_DIR/../utils/modelzoo/Qwen3.5-9B}"
DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/VisuLogic}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:--1}"
MIN_P="${MIN_P:-0.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
MIN_PIXELS="${MIN_PIXELS:-50176}"
MAX_PIXELS="${MAX_PIXELS:-1003520}"
MAX_IMAGES_PER_PROMPT="${MAX_IMAGES_PER_PROMPT:-1}"
MAX_SAMPLES="${MAX_SAMPLES:--1}"
START_INDEX="${START_INDEX:-0}"
SEED="${SEED:-0}"

[[ -d "$CKPT" ]] || { echo "Checkpoint directory does not exist: $CKPT" >&2; exit 1; }
[[ -f "$DATA_ROOT/data.jsonl" && -f "$DATA_ROOT/images.zip" ]] || { echo "VisuLogic data is missing. Run ./VisuLogic/download_data.sh first." >&2; exit 1; }
[[ -f "$DATA_ROOT/images/00000.png" && -f "$DATA_ROOT/images/00999.png" ]] || { echo "VisuLogic images are not extracted. Run ./VisuLogic/download_data.sh first." >&2; exit 1; }
require_profile_value() {
    local name="$1" actual="$2" expected="$3"
    [[ "$actual" == "$expected" ]] || { echo "$name must be $expected for the VisuLogic profile" >&2; exit 1; }
}
require_profile_value TEMPERATURE "$TEMPERATURE" 0.0
require_profile_value TOP_P "$TOP_P" 1.0
require_profile_value TOP_K "$TOP_K" -1
require_profile_value MIN_P "$MIN_P" 0.0
require_profile_value PRESENCE_PENALTY "$PRESENCE_PENALTY" 0.0
require_profile_value REPETITION_PENALTY "$REPETITION_PENALTY" 1.0
require_profile_value MAX_TOKENS "$MAX_TOKENS" 8192
require_profile_value SEED "$SEED" 0
require_profile_value MAX_MODEL_LEN "$MAX_MODEL_LEN" 32768
require_profile_value MIN_PIXELS "$MIN_PIXELS" 50176
require_profile_value MAX_PIXELS "$MAX_PIXELS" 1003520
require_profile_value MAX_IMAGES_PER_PROMPT "$MAX_IMAGES_PER_PROMPT" 1

CKPT="$(realpath "$CKPT")"
DATA_ROOT="$(realpath "$DATA_ROOT")"
CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
PROFILE="visulogic-full-paper-cot-boxed-nonthinking-greedy"
SPEC="dataset=VisuLogic revision=3e483f8cca0bc766ecc5f70299f2b8a34b5035ca evaluator=00fba6ddafdc0d6805a4b9455c8df36502aeda2a start=${START_INDEX} max_samples=${MAX_SAMPLES} mode=non-thinking prompt_assembly=question+cot-no-separator temperature=${TEMPERATURE} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence_penalty=${PRESENCE_PENALTY} repetition_penalty=${REPETITION_PENALTY} max_tokens=${MAX_TOKENS} seed=${SEED} max_model_len=${MAX_MODEL_LEN} min_pixels=${MIN_PIXELS} max_pixels=${MAX_PIXELS} max_images=${MAX_IMAGES_PER_PROMPT} tensor_parallel=${TENSOR_PARALLEL_SIZE} batch_size=${BATCH_SIZE} gpu_memory_utilization=${GPU_MEMORY_UTILIZATION} parser=vlmevalkit-deterministic-hardened metric=exact-choice"
RUN_NAME="${RUN_NAME:-${CKPT_NAME}-${CKPT_HASH}-${PROFILE}}"
[[ "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Invalid RUN_NAME: $RUN_NAME" >&2; exit 1; }
RESULT_DIR="evaluation/results/$RUN_NAME"
mkdir -p "$RESULT_DIR"

write_guard() {
    local file="$1" value="$2" temporary
    if [[ -f "$file" && "$(<"$file")" != "$value" ]]; then
        echo "Refusing to resume $RUN_NAME with different checkpoint or sampling settings." >&2
        exit 1
    fi
    if [[ ! -f "$file" ]]; then
        temporary="${file}.tmp.$$"
        printf '%s\n' "$value" >"$temporary"
        mv "$temporary" "$file"
    fi
}
write_guard "$RESULT_DIR/checkpoint.path" "$CKPT"
write_guard "$RESULT_DIR/sampling.args" "$SPEC"

python evaluation/visulogic_eval.py infer \
    --model-path "$CKPT" --data-root "$DATA_ROOT" \
    --output "$RESULT_DIR/visulogic_predictions.json" \
    --start-index "$START_INDEX" --max-samples "$MAX_SAMPLES" \
    --disable-thinking --temperature "$TEMPERATURE" \
    --top-p "$TOP_P" --top-k "$TOP_K" --min-p "$MIN_P" \
    --presence-penalty "$PRESENCE_PENALTY" --repetition-penalty "$REPETITION_PENALTY" \
    --max-tokens "$MAX_TOKENS" --max-model-len "$MAX_MODEL_LEN" \
    --min-pixels "$MIN_PIXELS" --max-pixels "$MAX_PIXELS" \
    --max-images-per-prompt "$MAX_IMAGES_PER_PROMPT" \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
    --batch-size "$BATCH_SIZE" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --seed "$SEED" --resume

python evaluation/visulogic_eval.py score \
    --data-root "$DATA_ROOT" \
    --predictions "$RESULT_DIR/visulogic_predictions.json" \
    --output "$RESULT_DIR/visulogic_scored.json" \
    --metrics "$RESULT_DIR/visulogic_metrics.json" --overwrite
