#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BABYVISION_ROOT="${BABYVISION_ROOT:-${SCRIPT_DIR}/BabyVision}"
BABYVISION_DATA="${BABYVISION_DATA:-${BABYVISION_ROOT}/data/babyvision_data/meta_data.jsonl}"
EVALUATOR="${BABYVISION_EVALUATOR:-${BABYVISION_ROOT}/babyvision_eval/evaluate_vllm_model.py}"
SCORER="${BABYVISION_SCORER:-${BABYVISION_ROOT}/babyvision_eval/compute_score.py}"
CKPT="${CKPT:-/mnt/bn/bes-mllm-shared/zhangyuan.kevin/ARC-Zero/modelzoo/Qwen3.5-9B}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
NUM_PASSES="${BABYVISION_NUM_PASSES:-1}"
JUDGE_MODEL_NAME="${BABYVISION_JUDGE_MODEL_NAME:-gpt-5.2-2025-12-11}"

if [[ ! -d "$CKPT" ]]; then
    echo "Checkpoint directory does not exist: $CKPT" >&2
    exit 1
fi
if [[ ! -f "$BABYVISION_DATA" ]]; then
    echo "BabyVision metadata is missing: $BABYVISION_DATA" >&2
    exit 1
fi
if [[ ! -d "$(dirname "$BABYVISION_DATA")/images" ]]; then
    echo "BabyVision image directory is missing: $(dirname "$BABYVISION_DATA")/images" >&2
    exit 1
fi
if [[ ! -f "$EVALUATOR" ]]; then
    echo "BabyVision evaluator is missing: $EVALUATOR" >&2
    exit 1
fi
if [[ ! -f "$SCORER" ]]; then
    echo "BabyVision scorer is missing: $SCORER" >&2
    exit 1
fi
if [[ ! "$NUM_PASSES" =~ ^[1-9][0-9]*$ ]]; then
    echo "BABYVISION_NUM_PASSES must be a positive integer: $NUM_PASSES" >&2
    exit 1
fi
CKPT="$(realpath "$CKPT")"
BABYVISION_DATA="$(realpath "$BABYVISION_DATA")"

CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
SAMPLING_PROFILE="babyvision-thinking-gpt52-judge-32k"
SAMPLING_SPEC="split=full prompt=boxed-answer mode=thinking temperature=1.0 top_p=0.95 top_k=20 min_p=0.0 presence_penalty=1.5 repetition_penalty=1.0 max_tokens=32768 max_model_len=32768 judge=${JUDGE_MODEL_NAME} num_passes=${NUM_PASSES}"
RUN_NAME="${RUN_NAME:-${CKPT_NAME}-${CKPT_HASH}-${SAMPLING_PROFILE}}"
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "RUN_NAME may contain only letters, digits, dot, underscore, and hyphen: $RUN_NAME" >&2
    exit 1
fi

RESULT_DIR="evaluation/results/$RUN_NAME"
mkdir -p "$RESULT_DIR"
CKPT_RECORD="$RESULT_DIR/checkpoint.path"
if [[ -f "$CKPT_RECORD" ]]; then
    RECORDED_CKPT="$(<"$CKPT_RECORD")"
    if [[ "$RECORDED_CKPT" != "$CKPT" ]]; then
        echo "Refusing to resume a BabyVision result directory created for another checkpoint." >&2
        echo "Recorded: $RECORDED_CKPT" >&2
        echo "Current:  $CKPT" >&2
        echo "Choose a different RUN_NAME." >&2
        exit 1
    fi
else
    printf '%s\n' "$CKPT" >"$CKPT_RECORD"
fi

SAMPLING_RECORD="$RESULT_DIR/sampling.args"
if [[ -f "$SAMPLING_RECORD" ]]; then
    RECORDED_SAMPLING="$(<"$SAMPLING_RECORD")"
    if [[ "$RECORDED_SAMPLING" != "$SAMPLING_SPEC" ]]; then
        echo "Refusing to resume BabyVision results generated with different settings." >&2
        echo "Recorded: $RECORDED_SAMPLING" >&2
        echo "Current:  $SAMPLING_SPEC" >&2
        echo "Choose a different RUN_NAME." >&2
        exit 1
    fi
elif compgen -G "$RESULT_DIR/vllm_model_results_run_*.json" >/dev/null; then
    echo "Refusing to resume BabyVision results without a sampling record." >&2
    echo "Choose a different RUN_NAME." >&2
    exit 1
else
    printf '%s\n' "$SAMPLING_SPEC" >"$SAMPLING_RECORD"
fi

JUDGE_ARGS=(--judge-model-name "$JUDGE_MODEL_NAME")
if [[ -n "${BABYVISION_JUDGE_API_KEY:-}" ]]; then
    JUDGE_ARGS+=(--judge-api-key "$BABYVISION_JUDGE_API_KEY")
fi
if [[ -n "${BABYVISION_JUDGE_ENDPOINT:-}" ]]; then
    JUDGE_ARGS+=(--judge-endpoint "$BABYVISION_JUDGE_ENDPOINT")
fi
if [[ -n "${BABYVISION_JUDGE_API_VERSION:-}" ]]; then
    JUDGE_ARGS+=(--judge-api-version "$BABYVISION_JUDGE_API_VERSION")
fi

echo "Checkpoint: $CKPT"
echo "Run name:   $RUN_NAME"
echo "Results:    $SCRIPT_DIR/$RESULT_DIR"

python "$EVALUATOR" \
    --model-path "$CKPT" \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
    --test-json-path "$BABYVISION_DATA" \
    --output-dir "$RESULT_DIR" \
    --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
    --num-passes "$NUM_PASSES" \
    --resume \
    "${JUDGE_ARGS[@]}"

RESULT_FILES=()
for ((pass = 1; pass <= NUM_PASSES; pass++)); do
    result_file="$RESULT_DIR/vllm_model_results_run_${pass}.json"
    if [[ ! -f "$result_file" ]]; then
        echo "BabyVision result file is missing after inference: $result_file" >&2
        exit 1
    fi
    RESULT_FILES+=("$result_file")
done
python "$SCORER" "${RESULT_FILES[@]}" >"$RESULT_DIR/babyvision_metrics.txt"
cat "$RESULT_DIR/babyvision_metrics.txt"
