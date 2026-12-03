#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Override these from the command line when evaluating another checkpoint:
#   CKPT=/path/to/checkpoint RUN_NAME=arc_grpo_step12 ./eval.sh
CKPT="${CKPT:-/mnt/bn/bes-mllm-shared/zhangyuan.kevin/ARC-Zero/modelzoo/Qwen3.5-9B}"
if [[ ! -d "$CKPT" ]]; then
    echo "Checkpoint directory does not exist: $CKPT" >&2
    exit 1
fi
CKPT="$(realpath "$CKPT")"

# The hash prevents checkpoints with the same basename in different directories
# from sharing resume files. RUN_NAME can be supplied for a human-readable name.
CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
SAMPLING_PROFILE="default-sampling"
SAMPLING_SPEC="script-defaults temperature=0.0 top_p=1.0 top_k=-1 min_p=0.0 presence_penalty=0.0 repetition_penalty=1.0 thinking=checkpoint-default"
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

echo "Checkpoint: $CKPT"
echo "Run name:   $RUN_NAME"
echo "Results:    $SCRIPT_DIR/$RESULT_DIR"

SAMPLING_RECORD="$RESULT_DIR/sampling.args"
if [[ -f "$SAMPLING_RECORD" ]]; then
    RECORDED_SAMPLING="$(<"$SAMPLING_RECORD")"
    if [[ "$RECORDED_SAMPLING" != "$SAMPLING_SPEC" ]]; then
        echo "Refusing to resume results generated with different sampling parameters." >&2
        echo "Recorded: $RECORDED_SAMPLING" >&2
        echo "Current:  $SAMPLING_SPEC" >&2
        echo "Choose a different RUN_NAME." >&2
        exit 1
    fi
elif compgen -G "$RESULT_DIR/*_predictions.json" >/dev/null; then
    echo "Refusing to resume legacy results without a sampling.args record." >&2
    echo "Choose a new RUN_NAME so the new sampling configuration starts cleanly." >&2
    exit 1
else
    printf '%s\n' "$SAMPLING_SPEC" >"$SAMPLING_RECORD"
fi

# mathverse testmini leaderboard protocol (query_wo / direct)
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python evaluation/mathverse_eval.py infer \
    --model-path "$CKPT" \
    --output "$RESULT_DIR/mathverse_predictions.json" \
    --variant multimodal \
    --prompt-style direct \
    --resume

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python evaluation/mathverse_eval.py score \
    --predictions "$RESULT_DIR/mathverse_predictions.json" \
    --output "$RESULT_DIR/mathverse_scored.json" \
    --metrics "$RESULT_DIR/mathverse_metrics.json" \
    --scoring-mode strict \
    --resume
