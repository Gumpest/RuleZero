#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CKPT="${CKPT:-/mnt/bn/bes-mllm-shared/zhangyuan.kevin/ARC-Zero/modelzoo/Qwen3.5-9B}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

if [[ ! -d "$CKPT" ]]; then
    echo "Checkpoint directory does not exist: $CKPT" >&2
    exit 1
fi
CKPT="$(realpath "$CKPT")"

CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
SAMPLING_PROFILE="mmmu-val-thinking-final-json-8k"
SAMPLING_SPEC="split=validation shots=0 mode=thinking temperature=1.0 top_p=0.95 top_k=20 min_p=0.0 presence_penalty=1.5 repetition_penalty=1.0 max_tokens=8192 max_images=7 prompt=final-json-short-answer parse=robust-final-first"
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
        echo "Refusing to resume a result directory created for another checkpoint." >&2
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
        echo "Refusing to resume results generated with different MMMU settings." >&2
        echo "Recorded: $RECORDED_SAMPLING" >&2
        echo "Current:  $SAMPLING_SPEC" >&2
        echo "Choose a different RUN_NAME." >&2
        exit 1
    fi
elif compgen -G "$RESULT_DIR/mmmu_predictions.json" >/dev/null; then
    echo "Refusing to resume legacy MMMU results without a sampling.args record." >&2
    echo "Choose a new RUN_NAME." >&2
    exit 1
else
    printf '%s\n' "$SAMPLING_SPEC" >"$SAMPLING_RECORD"
fi

echo "Checkpoint: $CKPT"
echo "Run name:   $RUN_NAME"
echo "Results:    $SCRIPT_DIR/$RESULT_DIR"
echo "vLLM GPUs:  $TENSOR_PARALLEL_SIZE"

# Use Qwen3.5's recommended thinking profile. Multiple-choice prompts request a
# final JSON object; open questions request a final short answer.
python evaluation/mmmu_eval.py infer \
    --model-path "$CKPT" \
    --output "$RESULT_DIR/mmmu_predictions.json" \
    --enable-thinking \
    --temperature 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.0 \
    --presence-penalty 1.5 \
    --repetition-penalty 1.0 \
    --max-tokens 8192 \
    --max-images-per-prompt 7 \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
    --batch-size "$BATCH_SIZE" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --resume

python evaluation/mmmu_eval.py score \
    --predictions "$RESULT_DIR/mmmu_predictions.json" \
    --output "$RESULT_DIR/mmmu_scored.json" \
    --metrics "$RESULT_DIR/mmmu_metrics.json" \
    --fallback-seed 42 \
    --overwrite
