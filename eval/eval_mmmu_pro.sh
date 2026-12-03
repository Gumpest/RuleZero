#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CKPT="${CKPT:-/mnt/bn/bes-mllm-shared/zhangyuan.kevin/ARC-Zero/modelzoo/Qwen3.5-9B}"
SETTING="${SETTING:-standard_10}"
PROMPT_MODE="${PROMPT_MODE:-cot}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_TOKENS="${MAX_TOKENS:-}"

if [[ ! -d "$CKPT" ]]; then
    echo "Checkpoint directory does not exist: $CKPT" >&2
    exit 1
fi
case "$SETTING" in
    all|standard_10|standard_4|vision) ;;
    *) echo "SETTING must be all, standard_10, standard_4, or vision: $SETTING" >&2; exit 1 ;;
esac
case "$PROMPT_MODE" in
    direct|cot) ;;
    *) echo "PROMPT_MODE must be direct or cot: $PROMPT_MODE" >&2; exit 1 ;;
esac
CKPT="$(realpath "$CKPT")"

if [[ "$SETTING" == "all" ]]; then
    SETTINGS=(standard_10 vision)
    SETTING_SPEC="standard_10,vision"
else
    SETTINGS=("$SETTING")
    SETTING_SPEC="$SETTING"
fi

if [[ "$PROMPT_MODE" == "direct" ]]; then
    MODE_TAG="nonthinking"
    THINKING_FLAG="--disable-thinking"
    TEMPERATURE="0.0"
    TOP_P="1.0"
    TOP_K="-1"
    MIN_P="0.0"
    PRESENCE_PENALTY="0.0"
    REPETITION_PENALTY="1.0"
    EFFECTIVE_MAX_TOKENS="${MAX_TOKENS:-128}"
else
    MODE_TAG="thinking"
    THINKING_FLAG="--enable-thinking"
    TEMPERATURE="1.0"
    TOP_P="0.95"
    TOP_K="20"
    MIN_P="0.0"
    PRESENCE_PENALTY="1.5"
    REPETITION_PENALTY="1.0"
    EFFECTIVE_MAX_TOKENS="${MAX_TOKENS:-32768}"
fi
if [[ ! "$EFFECTIVE_MAX_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_TOKENS must be a positive integer: $EFFECTIVE_MAX_TOKENS" >&2
    exit 1
fi
if [[ "$PROMPT_MODE" == "direct" ]] && (( EFFECTIVE_MAX_TOKENS > 128 )); then
    echo "MMMU-Pro direct mode requires MAX_TOKENS <= 128: $EFFECTIVE_MAX_TOKENS" >&2
    exit 1
fi

CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
SAMPLING_PROFILE="mmmu-pro-${SETTING}-${PROMPT_MODE}-${MODE_TAG}-${EFFECTIVE_MAX_TOKENS}t"
SAMPLING_SPEC="settings=${SETTING_SPEC} prompt_mode=${PROMPT_MODE} split=test shots=0 mode=${MODE_TAG} temperature=${TEMPERATURE} top_p=${TOP_P} top_k=${TOP_K} min_p=${MIN_P} presence_penalty=${PRESENCE_PENALTY} repetition_penalty=${REPETITION_PENALTY} max_tokens=${EFFECTIVE_MAX_TOKENS} max_model_len=${MAX_MODEL_LEN} max_images=40"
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

SAMPLING_RECORD="$RESULT_DIR/mmmu_pro_sampling.args"
if [[ -f "$SAMPLING_RECORD" ]]; then
    RECORDED_SAMPLING="$(<"$SAMPLING_RECORD")"
    if [[ "$RECORDED_SAMPLING" != "$SAMPLING_SPEC" ]]; then
        echo "Refusing to resume MMMU-Pro results generated with different settings." >&2
        echo "Recorded: $RECORDED_SAMPLING" >&2
        echo "Current:  $SAMPLING_SPEC" >&2
        echo "Choose a different RUN_NAME." >&2
        exit 1
    fi
else
    for EVAL_SETTING in "${SETTINGS[@]}"; do
        if [[ -f "$RESULT_DIR/mmmu_pro_${EVAL_SETTING}_predictions.json" ]]; then
            echo "Refusing to resume MMMU-Pro results without a sampling record." >&2
            echo "Choose a different RUN_NAME." >&2
            exit 1
        fi
    done
    printf '%s\n' "$SAMPLING_SPEC" >"$SAMPLING_RECORD"
fi

echo "Checkpoint:  $CKPT"
echo "Run name:    $RUN_NAME"
echo "Setting:     $SETTING"
echo "Prompt mode: $PROMPT_MODE"
echo "Mode:        $MODE_TAG"
echo "Results:     $SCRIPT_DIR/$RESULT_DIR"

for EVAL_SETTING in "${SETTINGS[@]}"; do
    python evaluation/mmmu_pro_eval.py infer \
        --model-path "$CKPT" \
        --output "$RESULT_DIR/mmmu_pro_${EVAL_SETTING}_predictions.json" \
        --setting "$EVAL_SETTING" \
        --prompt-mode "$PROMPT_MODE" \
        "$THINKING_FLAG" \
        --temperature "$TEMPERATURE" \
        --top-p "$TOP_P" \
        --top-k "$TOP_K" \
        --min-p "$MIN_P" \
        --presence-penalty "$PRESENCE_PENALTY" \
        --repetition-penalty "$REPETITION_PENALTY" \
        --max-tokens "$EFFECTIVE_MAX_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-images-per-prompt 40 \
        --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
        --batch-size "$BATCH_SIZE" \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --resume

    python evaluation/mmmu_pro_eval.py score \
        --predictions "$RESULT_DIR/mmmu_pro_${EVAL_SETTING}_predictions.json" \
        --output "$RESULT_DIR/mmmu_pro_${EVAL_SETTING}_scored.json" \
        --metrics "$RESULT_DIR/mmmu_pro_${EVAL_SETTING}_metrics.json" \
        --setting "$EVAL_SETTING" \
        --prompt-mode "$PROMPT_MODE" \
        --fallback-seed 42 \
        --overwrite
done

if [[ "$SETTING" == "all" ]]; then
    python evaluation/mmmu_pro_eval.py aggregate \
        --standard-10-metrics "$RESULT_DIR/mmmu_pro_standard_10_metrics.json" \
        --vision-metrics "$RESULT_DIR/mmmu_pro_vision_metrics.json" \
        --output "$RESULT_DIR/mmmu_pro_aggregate_metrics.json" \
        --prompt-mode "$PROMPT_MODE" \
        --checkpoint "$CKPT" \
        --overwrite
fi
