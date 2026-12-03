#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CKPT="${CKPT:-/mnt/bn/bes-mllm-shared/zhangyuan.kevin/ARC-Zero/modelzoo/Qwen3.5-9B}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-32}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
MIN_PIXELS="${MIN_PIXELS:-65536}"
MAX_PIXELS="${MAX_PIXELS:-16777216}"
SCORING_MODE="${SCORING_MODE:-relaxed_union_judge}"
JUDGE_MODEL="${JUDGE_MODEL:-${JUDGE_MODEL_NAME:-gpt-5.2-2025-12-11}}"
JUDGE_BACKEND="${JUDGE_BACKEND:-azure}"
JUDGE_AZURE_ENDPOINT="${JUDGE_AZURE_ENDPOINT:-${JUDGE_ENDPOINT:-https://aidp.bytedance.net/api/modelhub/online/v2/crawl}}"
JUDGE_API_VERSION="${JUDGE_API_VERSION:-2024-02-01}"
JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-16}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-32}"
JUDGE_RETRIES="${JUDGE_RETRIES:-3}"
JUDGE_AUX_ATTEMPTS="${JUDGE_AUX_ATTEMPTS:-5}"
SEED="${SEED:-0}"

if [[ ! -d "$CKPT" ]]; then
    echo "Checkpoint directory does not exist: $CKPT" >&2
    exit 1
fi
case "$SCORING_MODE" in
    vlmeval) ;;
    vlmeval_aux_judge|legacy_gpt_judge|relaxed_union_judge)
    JUDGE_API_KEY="${JUDGE_API_KEY:-${OPENAI_API_KEY:-}}"
    if [[ -z "$JUDGE_API_KEY" && -f "$SCRIPT_DIR/eval_perceptionbench.sh" ]]; then
        JUDGE_API_KEY="$(sed -n 's/^JUDGE_API_KEY=.*OPENAI_API_KEY:-\([^}]*\)}}"$/\1/p' "$SCRIPT_DIR/eval_perceptionbench.sh")"
    fi
    if [[ -z "$JUDGE_API_KEY" ]]; then
        echo "$SCORING_MODE requires JUDGE_API_KEY or OPENAI_API_KEY." >&2
        exit 1
    fi
    export JUDGE_API_KEY JUDGE_MODEL JUDGE_BACKEND JUDGE_AZURE_ENDPOINT JUDGE_API_VERSION
    ;;
    *)
    echo "SCORING_MODE must be vlmeval, vlmeval_aux_judge, legacy_gpt_judge, or relaxed_union_judge: $SCORING_MODE" >&2
    exit 1
    ;;
esac
CKPT="$(realpath "$CKPT")"

CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
SAMPLING_PROFILE="hallusionbench-visual-only-raw-nonthinking-general-32k"
SAMPLING_SPEC="mode=non-thinking temperature=0.7 top_p=0.8 top_k=20 min_p=0.0 presence_penalty=1.5 repetition_penalty=1.0 seed=${SEED} max_tokens=${MAX_TOKENS} max_model_len=${MAX_MODEL_LEN} min_pixels=${MIN_PIXELS} max_pixels=${MAX_PIXELS} prompt=raw dataset=visual-only-951"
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

SAMPLING_RECORD="$RESULT_DIR/hallusionbench_sampling.args"
if [[ -f "$SAMPLING_RECORD" ]]; then
    RECORDED_SAMPLING="$(<"$SAMPLING_RECORD")"
    if [[ "$RECORDED_SAMPLING" != "$SAMPLING_SPEC" ]]; then
        echo "Refusing to resume HallusionBench results generated with different settings." >&2
        echo "Recorded: $RECORDED_SAMPLING" >&2
        echo "Current:  $SAMPLING_SPEC" >&2
        echo "Choose a different RUN_NAME." >&2
        exit 1
    fi
elif [[ -f "$RESULT_DIR/hallusionbench_predictions.json" ]]; then
    echo "Refusing to resume HallusionBench results without a sampling record." >&2
    echo "Choose a different RUN_NAME." >&2
    exit 1
else
    printf '%s\n' "$SAMPLING_SPEC" >"$SAMPLING_RECORD"
fi

echo "Checkpoint: $CKPT"
echo "Run name:   $RUN_NAME"
echo "Scoring:    $SCORING_MODE"
echo "Results:    $SCRIPT_DIR/$RESULT_DIR"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" python evaluation/hallusionbench_eval.py infer \
    --model-path "$CKPT" \
    --output "$RESULT_DIR/hallusionbench_predictions.json" \
    --prompt-style raw \
    --disable-thinking \
    --temperature 0.7 \
    --top-p 0.8 \
    --top-k 20 \
    --min-p 0.0 \
    --presence-penalty 1.5 \
    --repetition-penalty 1.0 \
    --seed "$SEED" \
    --max-tokens "$MAX_TOKENS" \
    --max-model-len "$MAX_MODEL_LEN" \
    --min-pixels "$MIN_PIXELS" \
    --max-pixels "$MAX_PIXELS" \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
    --batch-size "$BATCH_SIZE" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --resume

SCORE_STEM="hallusionbench"
if [[ "$SCORING_MODE" != "vlmeval" ]]; then
    SCORE_STEM="hallusionbench_$SCORING_MODE"
fi
if [[ "$SCORING_MODE" == "vlmeval" ]]; then
    SCORING_SPEC="mode=vlmeval extraction=exact_matching dataset=visual-only-951"
elif [[ "$SCORING_MODE" == "vlmeval_aux_judge" ]]; then
    SCORING_SPEC="mode=vlmeval_aux_judge extraction=exact_then_unknown_only_aux dataset=visual-only-951 backend=${JUDGE_BACKEND} judge_model=${JUDGE_MODEL} aux_attempts=${JUDGE_AUX_ATTEMPTS} max_tokens=${JUDGE_MAX_TOKENS} retries=${JUDGE_RETRIES}"
elif [[ "$SCORING_MODE" == "relaxed_union_judge" ]]; then
    SCORING_SPEC="mode=relaxed_union_judge policy=strict_or_semantic semantic_scope=strict_incorrect_only dataset=visual-only-951 backend=${JUDGE_BACKEND} judge_model=${JUDGE_MODEL} aux_attempts=${JUDGE_AUX_ATTEMPTS} max_tokens=${JUDGE_MAX_TOKENS} retries=${JUDGE_RETRIES}"
else
    SCORING_SPEC="mode=legacy_gpt_judge backend=${JUDGE_BACKEND} judge_model=$JUDGE_MODEL max_tokens=${JUDGE_MAX_TOKENS} retries=${JUDGE_RETRIES}"
fi
SCORING_RECORD="$RESULT_DIR/${SCORE_STEM}_scoring.args"
if [[ -f "$SCORING_RECORD" ]]; then
    RECORDED_SCORING="$(<"$SCORING_RECORD")"
    if [[ "$RECORDED_SCORING" != "$SCORING_SPEC" ]]; then
        echo "Refusing to resume HallusionBench scores produced with different settings." >&2
        echo "Recorded: $RECORDED_SCORING" >&2
        echo "Current:  $SCORING_SPEC" >&2
        echo "Choose a different RUN_NAME." >&2
        exit 1
    fi
elif [[ -f "$RESULT_DIR/${SCORE_STEM}_scored.json" ]]; then
    echo "Refusing to resume HallusionBench scores without a scoring record." >&2
    echo "Choose a different RUN_NAME." >&2
    exit 1
else
    printf '%s\n' "$SCORING_SPEC" >"$SCORING_RECORD"
fi
SCORE_ARGS=(
    --predictions "$RESULT_DIR/hallusionbench_predictions.json"
    --output "$RESULT_DIR/${SCORE_STEM}_scored.json"
    --metrics "$RESULT_DIR/${SCORE_STEM}_metrics.json"
    --scoring-mode "$SCORING_MODE"
    --judge-concurrency "$JUDGE_CONCURRENCY"
    --resume
)
if [[ "$SCORING_MODE" != "vlmeval" ]]; then
    SCORE_ARGS+=(
        --judge-backend "$JUDGE_BACKEND"
        --judge-model "$JUDGE_MODEL"
        --judge-max-tokens "$JUDGE_MAX_TOKENS"
        --judge-retries "$JUDGE_RETRIES"
        --judge-disable-proxy
        --judge-logid-header
    )
    if [[ -n "${JUDGE_BASE_URL:-}" ]]; then
        SCORE_ARGS+=(--judge-base-url "$JUDGE_BASE_URL")
    fi
    if [[ "$JUDGE_BACKEND" == "azure" ]]; then
        : "${JUDGE_AZURE_ENDPOINT:?Azure judge requires JUDGE_AZURE_ENDPOINT}"
        SCORE_ARGS+=(
            --judge-azure-endpoint "$JUDGE_AZURE_ENDPOINT"
            --judge-api-version "${JUDGE_API_VERSION:-2024-02-01}"
        )
    fi
    if [[ "$SCORING_MODE" == "vlmeval_aux_judge" || "$SCORING_MODE" == "relaxed_union_judge" ]]; then
        SCORE_ARGS+=(--judge-aux-attempts "$JUDGE_AUX_ATTEMPTS")
    fi
fi
python evaluation/hallusionbench_eval.py score "${SCORE_ARGS[@]}"
