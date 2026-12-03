#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BENCHMARK="humanevalplus"
MODE="${MODE:-all}"
CKPT="${CKPT:-/mnt/bn/bes-mllm-shared/zhangyuan.kevin/ARC-Zero/modelzoo/Qwen3.5-9B}"
DATA_FILE="${DATA_FILE:-$SCRIPT_DIR/EvalPlus/data/HumanEvalPlus-v0.1.10.jsonl.gz}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_TOKENS="${MAX_TOKENS:-768}"
SEED="${SEED:-0}"
SCORE_PARALLEL="${SCORE_PARALLEL:-}"
ALLOW_UNSAFE_LOCAL_EXECUTION="${ALLOW_UNSAFE_LOCAL_EXECUTION:-1}"

case "$MODE" in
    infer|score|all) ;;
    *) echo "MODE must be infer, score, or all: $MODE" >&2; exit 2 ;;
esac
if [[ "$ALLOW_UNSAFE_LOCAL_EXECUTION" != "0" && "$ALLOW_UNSAFE_LOCAL_EXECUTION" != "1" ]]; then
    echo "ALLOW_UNSAFE_LOCAL_EXECUTION must be 0 or 1." >&2
    exit 2
fi
export ALLOW_UNSAFE_LOCAL_EXECUTION
if [[ ! -f "$DATA_FILE" ]]; then
    echo "HumanEval+ v0.1.10 data is missing: $DATA_FILE" >&2
    echo "Run ./EvalPlus/download_data.sh first." >&2
    exit 1
fi
DATA_FILE="$(realpath "$DATA_FILE")"
"$PYTHON_BIN" evaluation/evalplus_eval.py validate-data \
    --benchmark "$BENCHMARK" --data-file "$DATA_FILE" >/dev/null

RESOLVED_CKPT=""
if [[ -d "$CKPT" ]]; then
    RESOLVED_CKPT="$(realpath "$CKPT")"
elif [[ "$MODE" != "score" ]]; then
    echo "Checkpoint directory does not exist: $CKPT" >&2
    exit 1
fi

if [[ -z "${RUN_NAME:-}" ]]; then
    if [[ -z "$RESOLVED_CKPT" ]]; then
        echo "RUN_NAME is required for MODE=score when CKPT is unavailable." >&2
        exit 1
    fi
    CKPT_NAME="$(printf '%s' "$(basename "$RESOLVED_CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
    CKPT_HASH="$(printf '%s' "$RESOLVED_CKPT" | sha256sum | cut -c1-10)"
    RUN_NAME="${CKPT_NAME}-${CKPT_HASH}-humanevalplus-v0.1.10-chat-greedy-nonthinking"
fi
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_NAME may contain only letters, digits, dot, underscore, and hyphen: $RUN_NAME" >&2
    exit 1
fi
if [[ -n "$SCORE_PARALLEL" && ! "$SCORE_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
    echo "SCORE_PARALLEL must be a positive integer: $SCORE_PARALLEL" >&2
    exit 1
fi

RESULT_DIR="$SCRIPT_DIR/evaluation/results/$RUN_NAME"
PREDICTIONS="$RESULT_DIR/humanevalplus_predictions.jsonl"
SANITIZED="$RESULT_DIR/humanevalplus_samples.sanitized.jsonl"
DIAGNOSTICS="$RESULT_DIR/humanevalplus_extraction_diagnostics.json"
SCORES="$RESULT_DIR/humanevalplus_eval_results.json"
METRICS="$RESULT_DIR/humanevalplus_metrics.json"
mkdir -p "$RESULT_DIR"

run_inference() {
    local checkpoint_record="$RESULT_DIR/checkpoint.path"
    if [[ -f "$checkpoint_record" ]]; then
        if [[ "$(<"$checkpoint_record")" != "$RESOLVED_CKPT" ]]; then
            echo "Refusing to resume a result directory created for another checkpoint." >&2
            exit 1
        fi
    else
        printf '%s\n' "$RESOLVED_CKPT" >"$checkpoint_record"
    fi
    "$PYTHON_BIN" evaluation/evalplus_eval.py infer \
        --benchmark "$BENCHMARK" \
        --data-file "$DATA_FILE" \
        --model-path "$RESOLVED_CKPT" \
        --output "$PREDICTIONS" \
        --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
        --batch-size "$BATCH_SIZE" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-tokens "$MAX_TOKENS" \
        --temperature 0 \
        --seed "$SEED" \
        --disable-thinking \
        --resume
}

run_scoring() {
    if [[ ! -f "$PREDICTIONS" ]]; then
        echo "Predictions are missing for MODE=$MODE: $PREDICTIONS" >&2
        exit 1
    fi
    local score_args=(
        score
        --benchmark "$BENCHMARK"
        --data-file "$DATA_FILE"
        --predictions "$PREDICTIONS"
        --sanitized-samples "$SANITIZED"
        --diagnostics "$DIAGNOSTICS"
        --output "$SCORES"
        --metrics "$METRICS"
        --resume
    )
    if [[ -n "$SCORE_PARALLEL" ]]; then
        score_args+=(--parallel "$SCORE_PARALLEL")
    fi
    "$SCRIPT_DIR/evaluation/run_evalplus_sandbox.sh" "${score_args[@]}"
}

echo "Benchmark:  $BENCHMARK"
echo "Mode:       $MODE"
echo "Run name:   $RUN_NAME"
echo "Data:       $DATA_FILE"
echo "Results:    $RESULT_DIR"
if [[ "$ALLOW_UNSAFE_LOCAL_EXECUTION" == "1" ]]; then
    echo "Execution:  local without Bubblewrap (default)"
else
    echo "Execution:  Bubblewrap required"
fi

case "$MODE" in
    infer) run_inference ;;
    score) run_scoring ;;
    all) run_inference; run_scoring ;;
esac
