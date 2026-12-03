#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CKPT="${CKPT:-/mnt/bn/bes-mllm-shared/zhangyuan.kevin/ARC-Zero/modelzoo/Qwen3.5-9B}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-32}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
SCORING_MODE="${SCORING_MODE:-gpt52_azure_judge}"
JUDGE_MODEL="${JUDGE_MODEL:-${JUDGE_MODEL_NAME:-gpt-5.2-2025-12-11}}"
JUDGE_BACKEND="${JUDGE_BACKEND:-azure}"
JUDGE_AZURE_ENDPOINT="${JUDGE_AZURE_ENDPOINT:-${JUDGE_ENDPOINT:-https://aidp.bytedance.net/api/modelhub/online/v2/crawl}}"
JUDGE_API_VERSION="${JUDGE_API_VERSION:-2024-02-01}"
JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-1}"
JUDGE_API_KEY="${JUDGE_API_KEY:-${OPENAI_API_KEY:-SOQMfqF8PzLpukRPOEBN4MIber15KdN1}}"

if [[ ! -d "$CKPT" ]]; then
    echo "Checkpoint directory does not exist: $CKPT" >&2
    exit 1
fi
CKPT="$(realpath "$CKPT")"
if [[ "$SCORING_MODE" != "gpt52_azure_judge" && "$SCORING_MODE" != "strict" ]]; then
    echo "SCORING_MODE must be gpt52_azure_judge or strict: $SCORING_MODE" >&2
    exit 1
fi
if [[ "$SCORING_MODE" == "gpt52_azure_judge" ]]; then
    if [[ -z "$JUDGE_API_KEY" ]]; then
        echo "gpt52 judge scoring requires JUDGE_API_KEY or OPENAI_API_KEY." >&2
        echo "For a non-comparable local diagnostic, set SCORING_MODE=strict." >&2
        exit 1
    fi
    export JUDGE_API_KEY JUDGE_MODEL JUDGE_BACKEND JUDGE_AZURE_ENDPOINT JUDGE_API_VERSION
fi

CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
SAMPLING_PROFILE="perceptionbench-thinking-gpt52-judge-32k"
SAMPLING_SPEC="dataset=revision-6ba8c313 mode=thinking temperature=1.0 top_p=0.95 top_k=20 min_p=0.0 presence_penalty=1.5 repetition_penalty=1.0 max_tokens=${MAX_TOKENS} max_model_len=${MAX_MODEL_LEN} prompt=official-unmodified"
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
        echo "Refusing to resume results generated with different PerceptionBench settings." >&2
        echo "Recorded: $RECORDED_SAMPLING" >&2
        echo "Current:  $SAMPLING_SPEC" >&2
        echo "Choose a different RUN_NAME." >&2
        exit 1
    fi
elif compgen -G "$RESULT_DIR/perceptionbench_predictions.json" >/dev/null; then
    echo "Refusing to resume legacy results without a sampling.args record." >&2
    echo "Choose a new RUN_NAME." >&2
    exit 1
else
    printf '%s\n' "$SAMPLING_SPEC" >"$SAMPLING_RECORD"
fi

if [[ "$SCORING_MODE" == "gpt52_azure_judge" ]]; then
    SCORING_SPEC="mode=gpt52_azure_judge backend=${JUDGE_BACKEND} judge_model=${JUDGE_MODEL} temperature=endpoint-default max_tokens=500 retries=3 endpoint=${JUDGE_AZURE_ENDPOINT} api_version=${JUDGE_API_VERSION} prompt_sha256=3736ab84d90d96a0344a25bf96a1d9ac2a0672656bbc1eeb01176f20cd3d6397"
else
    SCORING_SPEC="mode=strict diagnostic=true"
fi
SCORING_RECORD="$RESULT_DIR/scoring.args"
if [[ -f "$SCORING_RECORD" ]]; then
    RECORDED_SCORING="$(<"$SCORING_RECORD")"
    if [[ "$RECORDED_SCORING" != "$SCORING_SPEC" ]]; then
        echo "Refusing to resume results scored with different settings." >&2
        echo "Recorded: $RECORDED_SCORING" >&2
        echo "Current:  $SCORING_SPEC" >&2
        echo "Choose a different RUN_NAME." >&2
        exit 1
    fi
elif compgen -G "$RESULT_DIR/perceptionbench_scored.json" >/dev/null; then
    echo "Refusing to resume legacy scores without a scoring.args record." >&2
    echo "Choose a new RUN_NAME." >&2
    exit 1
else
    printf '%s\n' "$SCORING_SPEC" >"$SCORING_RECORD"
fi

echo "Checkpoint: $CKPT"
echo "Run name:   $RUN_NAME"
echo "Results:    $SCRIPT_DIR/$RESULT_DIR"
echo "Scoring:    $SCORING_MODE"

python evaluation/perceptionbench_eval.py infer \
    --model-path "$CKPT" \
    --output "$RESULT_DIR/perceptionbench_predictions.json" \
    --enable-thinking \
    --temperature 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.0 \
    --presence-penalty 1.5 \
    --repetition-penalty 1.0 \
    --max-tokens "$MAX_TOKENS" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-images-per-prompt 8 \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
    --batch-size "$BATCH_SIZE" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --resume

SCORE_ARGS=(
    --predictions "$RESULT_DIR/perceptionbench_predictions.json"
    --output "$RESULT_DIR/perceptionbench_scored.json"
    --metrics "$RESULT_DIR/perceptionbench_metrics.json"
    --scoring-mode "$SCORING_MODE"
    --judge-concurrency "$JUDGE_CONCURRENCY"
    --resume
)
if [[ "$SCORING_MODE" == "gpt52_azure_judge" ]]; then
    SCORE_ARGS+=(
        --judge-backend "$JUDGE_BACKEND"
        --judge-model "$JUDGE_MODEL"
        --judge-azure-endpoint "$JUDGE_AZURE_ENDPOINT"
        --judge-api-version "$JUDGE_API_VERSION"
        --judge-max-tokens 500
        --judge-retries 3
        --judge-disable-proxy
        --judge-logid-header
    )
fi
python evaluation/perceptionbench_eval.py score "${SCORE_ARGS[@]}"
