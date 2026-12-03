#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CKPT="${CKPT:-$SCRIPT_DIR/../utils/modelzoo/Qwen3.5-9B}"
DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/DA-2K/data}"
MODE="${MODE:-all}"
MANIFEST="$SCRIPT_DIR/DA-2K/manifest.json"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOKENS="${MAX_TOKENS:-16}"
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
REVISION="528f83c26f02a6a7a11c5a036dfc9ee19907ebd9"
PROFILE="da2k-release2068-marked-ab-nonthinking-greedy"
EVALUATOR="$SCRIPT_DIR/evaluation/da2k_eval.py"

case "$MODE" in
    all|infer|score) ;;
    *) echo "MODE must be all, infer, or score: $MODE" >&2; exit 1 ;;
esac

fail() {
    echo "$*" >&2
    exit 1
}

require_value() {
    local name="$1"
    local actual="$2"
    local expected="$3"
    [[ "$actual" == "$expected" ]] || fail "$name must be $expected for canonical DA-2K inference."
}

ensure_real_directory() {
    local directory="$1"
    if [[ -e "$directory" || -L "$directory" ]]; then
        [[ -d "$directory" && ! -L "$directory" ]] || fail "Refusing unsafe directory: $directory"
    else
        mkdir "$directory"
    fi
}

command -v "$PYTHON_BIN" >/dev/null || fail "Python executable is unavailable: $PYTHON_BIN"
[[ -f "$EVALUATOR" && ! -L "$EVALUATOR" ]] || fail "DA-2K evaluator is missing or unsafe: $EVALUATOR"
[[ -d "$CKPT" ]] || fail "Checkpoint directory does not exist: $CKPT"
[[ -d "$DATA_ROOT" && ! -L "$DATA_ROOT" ]] || \
    fail "DA-2K data are missing or unsafe. Run ./DA-2K/download_data.sh first."
[[ -f "$DATA_ROOT/annotations.json" && ! -L "$DATA_ROOT/annotations.json" ]] || \
    fail "DA-2K annotations are missing or unsafe. Run ./DA-2K/download_data.sh first."

require_value TEMPERATURE "$TEMPERATURE" 0.0
require_value TOP_P "$TOP_P" 1.0
require_value TOP_K "$TOP_K" -1
require_value MIN_P "$MIN_P" 0.0
require_value PRESENCE_PENALTY "$PRESENCE_PENALTY" 0.0
require_value REPETITION_PENALTY "$REPETITION_PENALTY" 1.0
require_value MAX_TOKENS "$MAX_TOKENS" 16
require_value MAX_MODEL_LEN "$MAX_MODEL_LEN" 32768
require_value MAX_IMAGES_PER_PROMPT "$MAX_IMAGES_PER_PROMPT" 1
require_value SEED "$SEED" 0
[[ "$START_INDEX" =~ ^[0-9]+$ ]] || fail "START_INDEX must be a non-negative integer."
[[ "$MAX_SAMPLES" == "-1" || "$MAX_SAMPLES" =~ ^[1-9][0-9]*$ ]] || \
    fail "MAX_SAMPLES must be -1 or a positive integer."
[[ "$TENSOR_PARALLEL_SIZE" =~ ^[1-9][0-9]*$ ]] || \
    fail "TENSOR_PARALLEL_SIZE must be a positive integer."
[[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || fail "BATCH_SIZE must be a positive integer."
[[ "$MIN_PIXELS" =~ ^[1-9][0-9]*$ ]] || fail "MIN_PIXELS must be a positive integer."
[[ "$MAX_PIXELS" =~ ^[1-9][0-9]*$ && "$MAX_PIXELS" -ge "$MIN_PIXELS" ]] || \
    fail "MAX_PIXELS must be an integer greater than or equal to MIN_PIXELS."

# Bind every run to freshly revalidated, pinned source data.
"$PYTHON_BIN" "$EVALUATOR" validate \
    --data-root "$DATA_ROOT" \
    --output "$MANIFEST" \
    --overwrite

CKPT="$(realpath "$CKPT")"
DATA_ROOT="$(realpath "$DATA_ROOT")"
CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
MANIFEST_SHA256="$(sha256sum "$MANIFEST")"
MANIFEST_SHA256="${MANIFEST_SHA256%% *}"
EVALUATOR_SHA256="$(sha256sum "$EVALUATOR")"
EVALUATOR_SHA256="${EVALUATOR_SHA256%% *}"
SPEC="dataset=depth-anything/DA-2K revision=${REVISION} release_images=1033 release_pairs=2068 manifest_sha256=${MANIFEST_SHA256} evaluator_sha256=${EVALUATOR_SHA256} assignment=annotation-order-parity-v1 marker=crosshair-red-A-blue-B-v1 start=${START_INDEX} max_samples=${MAX_SAMPLES} mode=non-thinking temperature=${TEMPERATURE} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence_penalty=${PRESENCE_PENALTY} repetition_penalty=${REPETITION_PENALTY} max_tokens=${MAX_TOKENS} max_model_len=${MAX_MODEL_LEN} min_pixels=${MIN_PIXELS} max_pixels=${MAX_PIXELS} max_images=${MAX_IMAGES_PER_PROMPT} seed=${SEED} metric=pair-accuracy"
RUN_NAME="${RUN_NAME:-${CKPT_NAME}-${CKPT_HASH}-${PROFILE}}"
[[ "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || fail "Invalid RUN_NAME: $RUN_NAME"

RESULT_ROOT="$SCRIPT_DIR/evaluation/results"
RESULT_DIR="$RESULT_ROOT/$RUN_NAME"
ensure_real_directory "$RESULT_ROOT"
ensure_real_directory "$RESULT_DIR"

PREDICTIONS="$RESULT_DIR/da2k_predictions.json"
SCORED="$RESULT_DIR/da2k_scored.json"
METRICS="$RESULT_DIR/da2k_metrics.json"
GUARD_FILES=(checkpoint.path data.path profile.tag sampling.args)
RESULT_FILES=("$PREDICTIONS" "$PREDICTIONS.partial.jsonl" "$SCORED" "$METRICS")
HAS_RESULTS=0
for file in "${RESULT_FILES[@]}"; do
    if [[ -e "$file" || -L "$file" ]]; then
        [[ -f "$file" && ! -L "$file" ]] || fail "Refusing unsafe DA-2K result file: $file"
        HAS_RESULTS=1
    fi
done
for name in "${GUARD_FILES[@]}"; do
    file="$RESULT_DIR/$name"
    if [[ -e "$file" || -L "$file" ]]; then
        [[ -f "$file" && ! -L "$file" ]] || fail "Refusing unsafe DA-2K guard file: $file"
    elif [[ "$HAS_RESULTS" -eq 1 ]]; then
        fail "Refusing to resume $RUN_NAME: result files exist without the complete guard set."
    fi
done

guard_value() {
    local file="$1"
    local value="$2"
    local temporary
    if [[ -f "$file" ]]; then
        [[ "$(<"$file")" == "$value" ]] || \
            fail "Refusing to resume $RUN_NAME with different DA-2K inputs or settings."
        return
    fi
    temporary="$(mktemp "$RESULT_DIR/.guard.XXXXXX")"
    printf '%s\n' "$value" >"$temporary"
    mv --no-clobber -- "$temporary" "$file"
    if [[ -e "$temporary" ]]; then
        rm -f -- "$temporary"
        [[ "$(<"$file")" == "$value" ]] || \
            fail "A conflicting DA-2K guard was created concurrently: $file"
    fi
}

guard_value "$RESULT_DIR/checkpoint.path" "$CKPT"
guard_value "$RESULT_DIR/data.path" "$DATA_ROOT"
guard_value "$RESULT_DIR/profile.tag" "$PROFILE"
guard_value "$RESULT_DIR/sampling.args" "$SPEC"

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
        --min-pixels "$MIN_PIXELS" \
        --max-pixels "$MAX_PIXELS" \
        --max-images-per-prompt "$MAX_IMAGES_PER_PROMPT" \
        --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
        --batch-size "$BATCH_SIZE" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --seed "$SEED" \
        --resume
fi

SCORE_PARTIAL_ARGS=()
if [[ "$START_INDEX" != "0" || "$MAX_SAMPLES" != "-1" ]]; then
    SCORE_PARTIAL_ARGS+=(--allow-partial)
fi

if [[ "$MODE" == "all" || "$MODE" == "score" ]]; then
    [[ -f "$PREDICTIONS" ]] || fail "Predictions are missing for score mode: $PREDICTIONS"
    "$PYTHON_BIN" "$EVALUATOR" score \
        --data-root "$DATA_ROOT" \
        --predictions "$PREDICTIONS" \
        --output "$SCORED" \
        --metrics "$METRICS" \
        "${SCORE_PARTIAL_ARGS[@]}" \
        --overwrite
fi
