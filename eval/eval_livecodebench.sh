#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${MODE:-all}"
case "$MODE" in
    infer|score|all) ;;
    *) echo "MODE must be infer, score, or all: $MODE" >&2; exit 1 ;;
esac

CKPT="${CKPT:-/mnt/bn/bes-mllm-shared/zhangyuan.kevin/ARC-Zero/modelzoo/Qwen3.5-9B}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/LiveCodeBench/data}"
DOWNLOAD_DATA="${DOWNLOAD_DATA:-1}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
SCORE_WORKERS="${SCORE_WORKERS:-12}"
SCORE_TIMEOUT="${SCORE_TIMEOUT:-6}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-8}"
ALLOW_UNSAFE_LOCAL_EXECUTION="${ALLOW_UNSAFE_LOCAL_EXECUTION:-1}"

if [[ "$DOWNLOAD_DATA" != "0" && "$DOWNLOAD_DATA" != "1" ]]; then
    echo "DOWNLOAD_DATA must be 0 or 1: $DOWNLOAD_DATA" >&2
    exit 1
fi
if [[ "$ALLOW_UNSAFE_LOCAL_EXECUTION" != "0" && "$ALLOW_UNSAFE_LOCAL_EXECUTION" != "1" ]]; then
    echo "ALLOW_UNSAFE_LOCAL_EXECUTION must be 0 or 1." >&2
    exit 1
fi
export ALLOW_UNSAFE_LOCAL_EXECUTION

if [[ -z "${RUN_NAME:-}" ]]; then
    if [[ ! -d "$CKPT" ]]; then
        echo "Checkpoint directory does not exist; set CKPT or RUN_NAME: $CKPT" >&2
        exit 1
    fi
    CKPT="$(realpath "$CKPT")"
    CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
    CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
    RUN_NAME="${CKPT_NAME}-${CKPT_HASH}-livecodebench-release-v5-n5-nonthinking-128k-16k-t06-k20"
fi
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_NAME may contain only letters, digits, dot, underscore, and hyphen: $RUN_NAME" >&2
    exit 1
fi

RESULT_DIR="$SCRIPT_DIR/evaluation/results/$RUN_NAME"
PREDICTIONS="$RESULT_DIR/livecodebench_predictions.jsonl"
SCORED="$RESULT_DIR/livecodebench_scored.jsonl"
METRICS="$RESULT_DIR/livecodebench_metrics.json"
mkdir -p "$RESULT_DIR"

prepare_data() {
    if [[ "$DOWNLOAD_DATA" == "1" ]]; then
        python3 LiveCodeBench/download_data.py --data-dir "$DATA_DIR"
    else
        python3 LiveCodeBench/download_data.py --data-dir "$DATA_DIR" --verify-only
    fi
}

run_infer() {
    if [[ ! -d "$CKPT" ]]; then
        echo "Checkpoint directory does not exist: $CKPT" >&2
        exit 1
    fi
    CKPT="$(realpath "$CKPT")"
    local checkpoint_record="$RESULT_DIR/checkpoint.path"
    local protocol_record="$RESULT_DIR/livecodebench.protocol"
    local protocol_spec="release_v5 n=5 temperature=0.6 top_p=0.95 top_k=20 max_tokens=16384 max_model_len=${MAX_MODEL_LEN} batch_size=${BATCH_SIZE} enable_thinking=false prompt=official-generic extraction=upstream-last-fence"
    if [[ -f "$checkpoint_record" && "$(<"$checkpoint_record")" != "$CKPT" ]]; then
        echo "Refusing to reuse RUN_NAME for a different checkpoint." >&2
        exit 1
    fi
    printf '%s\n' "$CKPT" >"$checkpoint_record"
    if [[ -f "$protocol_record" && "$(<"$protocol_record")" != "$protocol_spec" ]]; then
        echo "Refusing to resume results generated with a different LiveCodeBench protocol." >&2
        exit 1
    fi
    printf '%s\n' "$protocol_spec" >"$protocol_record"
    python3 evaluation/livecodebench_eval.py infer \
        --model-path "$CKPT" \
        --data-dir "$DATA_DIR" \
        --output "$PREDICTIONS" \
        --batch-size "$BATCH_SIZE" \
        --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --max-model-len "$MAX_MODEL_LEN" \
        --resume
}

run_score() {
    if [[ ! -f "$PREDICTIONS" ]]; then
        echo "Predictions do not exist: $PREDICTIONS" >&2
        exit 1
    fi
    python3 evaluation/livecodebench_eval.py score \
        --data-dir "$DATA_DIR" \
        --predictions "$PREDICTIONS" \
        --scored "$SCORED" \
        --metrics "$METRICS" \
        --workers "$SCORE_WORKERS" \
        --timeout "$SCORE_TIMEOUT" \
        --score-batch-size "$SCORE_BATCH_SIZE" \
        --resume
}

echo "LiveCodeBench mode: $MODE"
echo "Run name:           $RUN_NAME"
echo "Results:            $RESULT_DIR"
echo "Inference profile:  context=$MAX_MODEL_LEN output=16384 batch=$BATCH_SIZE n=5 temp=0.6 top_p=0.95 top_k=20 thinking=false"
if [[ "$ALLOW_UNSAFE_LOCAL_EXECUTION" == "1" ]]; then
    echo "Execution:          local without Bubblewrap (default)"
else
    echo "Execution:          Bubblewrap required"
fi
prepare_data
case "$MODE" in
    infer) run_infer ;;
    score) run_score ;;
    all) run_infer; run_score ;;
esac
