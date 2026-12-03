#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CKPT="${CKPT:-$SCRIPT_DIR/../utils/modelzoo/Qwen3.5-9B}"
DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/../ood_eval/MMSI-Bench}"
MODE="${MODE:-all}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:--1}"
MIN_P="${MIN_P:-0.0}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.0}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
MAX_IMAGES_PER_PROMPT="${MAX_IMAGES_PER_PROMPT:-10}"
MAX_SAMPLES="${MAX_SAMPLES:--1}"
START_INDEX="${START_INDEX:-0}"
SEED="${SEED:-0}"
REVISION="ec7c92bfaf7728fcca1d61e3e224e190af309436"
EXPECTED_SIZE="704672176"
EXPECTED_SHA256="72a9c94699ca88f3eba79f330ab28965ee537bccd7cbf563265982a6ff8b74b4"
PROFILE="mmsi-bench-nonthinking-greedy-2k"
EVALUATOR="$SCRIPT_DIR/evaluation/mmsi_bench_eval.py"

fail() {
    echo "$*" >&2
    exit 1
}

require_profile_value() {
    local name="$1"
    local actual="$2"
    local expected="$3"
    [[ "$actual" == "$expected" ]] || \
        fail "$name must be $expected for the canonical MMSI-Bench profile."
}

case "$MODE" in
    all|infer|score) ;;
    *) fail "MODE must be all, infer, or score: $MODE" ;;
esac

command -v "$PYTHON_BIN" >/dev/null || fail "Python executable is unavailable: $PYTHON_BIN"
[[ -f "$EVALUATOR" && ! -L "$EVALUATOR" ]] || \
    fail "MMSI-Bench evaluator is missing or unsafe: $EVALUATOR"
[[ -d "$CKPT" ]] || fail "Checkpoint directory does not exist: $CKPT"
[[ -d "$DATA_ROOT" && ! -L "$DATA_ROOT" ]] || \
    fail "MMSI-Bench data root is missing or unsafe. Run ./MMSI-Bench/download_data.sh first."
DATA_FILE="$DATA_ROOT/data/MMSI_Bench.parquet"
[[ -f "$DATA_FILE" && ! -L "$DATA_FILE" ]] || \
    fail "MMSI-Bench data is missing or unsafe. Run ./MMSI-Bench/download_data.sh first."
DATA_SIZE="$(stat -c '%s' "$DATA_FILE")"
[[ "$DATA_SIZE" == "$EXPECTED_SIZE" ]] || \
    fail "MMSI-Bench data has the wrong size: expected $EXPECTED_SIZE, got $DATA_SIZE"
DATA_SHA256="$(sha256sum "$DATA_FILE")"
DATA_SHA256="${DATA_SHA256%% *}"
[[ "$DATA_SHA256" == "$EXPECTED_SHA256" ]] || \
    fail "MMSI-Bench data has the wrong SHA-256: expected $EXPECTED_SHA256, got $DATA_SHA256"

require_profile_value TEMPERATURE "$TEMPERATURE" 0.0
require_profile_value TOP_P "$TOP_P" 1.0
require_profile_value TOP_K "$TOP_K" -1
require_profile_value MIN_P "$MIN_P" 0.0
require_profile_value PRESENCE_PENALTY "$PRESENCE_PENALTY" 0.0
require_profile_value REPETITION_PENALTY "$REPETITION_PENALTY" 1.0
require_profile_value MAX_TOKENS "$MAX_TOKENS" 2048
require_profile_value MAX_MODEL_LEN "$MAX_MODEL_LEN" 32768
require_profile_value MAX_IMAGES_PER_PROMPT "$MAX_IMAGES_PER_PROMPT" 10
require_profile_value SEED "$SEED" 0

[[ "$START_INDEX" =~ ^[0-9]+$ ]] || fail "START_INDEX must be a non-negative integer."
[[ "$MAX_SAMPLES" == "-1" || "$MAX_SAMPLES" =~ ^[1-9][0-9]*$ ]] || \
    fail "MAX_SAMPLES must be -1 or a positive integer."
[[ "$TENSOR_PARALLEL_SIZE" =~ ^[1-9][0-9]*$ ]] || \
    fail "TENSOR_PARALLEL_SIZE must be a positive integer."
[[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || fail "BATCH_SIZE must be a positive integer."

CKPT="$(realpath "$CKPT")"
DATA_ROOT="$(realpath "$DATA_ROOT")"
CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
SPEC="dataset=RunsenXu/MMSI-Bench revision=${REVISION} file=data/MMSI_Bench.parquet file_sha256=${EXPECTED_SHA256} start=${START_INDEX} max_samples=${MAX_SAMPLES} mode=non-thinking temperature=${TEMPERATURE} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence_penalty=${PRESENCE_PENALTY} repetition_penalty=${REPETITION_PENALTY} max_tokens=${MAX_TOKENS} max_model_len=${MAX_MODEL_LEN} max_images=${MAX_IMAGES_PER_PROMPT} seed=${SEED}"
RUN_NAME="${RUN_NAME:-${CKPT_NAME}-${CKPT_HASH}-${PROFILE}}"
[[ "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || fail "Invalid RUN_NAME: $RUN_NAME"

RESULT_DIR="$SCRIPT_DIR/evaluation/results/$RUN_NAME"
mkdir -p "$RESULT_DIR"

guard_value() {
    local file="$1"
    local value="$2"
    local temporary
    if [[ -f "$file" ]]; then
        [[ "$(<"$file")" == "$value" ]] || \
            fail "Refusing to resume $RUN_NAME with a different checkpoint, dataset, or MMSI-Bench profile."
        return
    fi
    temporary="$(mktemp "$RESULT_DIR/.guard.XXXXXX")"
    printf '%s\n' "$value" >"$temporary"
    mv "$temporary" "$file"
}

guard_value "$RESULT_DIR/checkpoint.path" "$CKPT"
guard_value "$RESULT_DIR/data.path" "$DATA_ROOT"
guard_value "$RESULT_DIR/sampling.args" "$SPEC"

PREDICTIONS="$RESULT_DIR/mmsi_bench_predictions.json"
SCORED="$RESULT_DIR/mmsi_bench_scored.json"
METRICS="$RESULT_DIR/mmsi_bench_metrics.json"

echo "Checkpoint: $CKPT"
echo "Run name:   $RUN_NAME"
echo "Results:    $RESULT_DIR"

if [[ "$MODE" == "all" || "$MODE" == "infer" ]]; then
    "$PYTHON_BIN" "$EVALUATOR" infer \
        --model-path "$CKPT" \
        --data-root "$DATA_ROOT" \
        --output "$PREDICTIONS" \
        --start-index "$START_INDEX" \
        --max-samples "$MAX_SAMPLES" \
        --disable-thinking \
        --temperature "$TEMPERATURE" \
        --top-p "$TOP_P" \
        --top-k "$TOP_K" \
        --min-p "$MIN_P" \
        --presence-penalty "$PRESENCE_PENALTY" \
        --repetition-penalty "$REPETITION_PENALTY" \
        --max-tokens "$MAX_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-images-per-prompt "$MAX_IMAGES_PER_PROMPT" \
        --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
        --batch-size "$BATCH_SIZE" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --seed "$SEED" \
        --resume
fi

if [[ "$MODE" == "all" || "$MODE" == "score" ]]; then
    [[ -f "$PREDICTIONS" ]] || fail "Predictions are missing for score mode: $PREDICTIONS"
    SCORE_PARTIAL_ARGS=()
    if [[ "$START_INDEX" != "0" || "$MAX_SAMPLES" != "-1" ]]; then
        SCORE_PARTIAL_ARGS+=(--allow-partial)
    fi
    "$PYTHON_BIN" "$EVALUATOR" score \
        --data-root "$DATA_ROOT" \
        --predictions "$PREDICTIONS" \
        --output "$SCORED" \
        --metrics "$METRICS" \
        "${SCORE_PARTIAL_ARGS[@]}" \
        --overwrite
fi
