#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CKPT="${CKPT:-$SCRIPT_DIR/../utils/modelzoo/Qwen3.5-9B}"
DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/LogicVista}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
MAX_SAMPLES="${MAX_SAMPLES:--1}"
START_INDEX="${START_INDEX:-0}"
SEED="${SEED:-0}"

[[ -d "$CKPT" ]] || { echo "Checkpoint directory does not exist: $CKPT" >&2; exit 1; }
[[ -f "$DATA_ROOT/data/test-00000-of-00001.parquet" ]] || { echo "LogicVista data is missing. Run ./LogicVista/download_data.sh first." >&2; exit 1; }
CKPT="$(realpath "$CKPT")"
DATA_ROOT="$(realpath "$DATA_ROOT")"
CKPT_NAME="$(printf '%s' "$(basename "$CKPT")" | tr -cs 'A-Za-z0-9._-' '_')"
CKPT_HASH="$(printf '%s' "$CKPT" | sha256sum | cut -c1-10)"
PROFILE="logicvista-thinking-final-answer-32k"
SPEC="dataset=LogicVista revision=6da949acf6ae287b59c98d1a92c8c650dd02550d start=${START_INDEX} max_samples=${MAX_SAMPLES} mode=thinking temperature=1.0 top_p=0.95 top_k=20 min_p=0 presence_penalty=1.5 repetition_penalty=1 max_tokens=${MAX_TOKENS} max_model_len=${MAX_MODEL_LEN} seed=${SEED} parse=answer-list metric=exact-set"
RUN_NAME="${RUN_NAME:-${CKPT_NAME}-${CKPT_HASH}-${PROFILE}}"
[[ "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Invalid RUN_NAME: $RUN_NAME" >&2; exit 1; }
RESULT_DIR="evaluation/results/$RUN_NAME"
mkdir -p "$RESULT_DIR"

for pair in "checkpoint.path:$CKPT" "sampling.args:$SPEC"; do
    file="$RESULT_DIR/${pair%%:*}"
    value="${pair#*:}"
    if [[ -f "$file" && "$(<"$file")" != "$value" ]]; then
        echo "Refusing to resume $RUN_NAME with different checkpoint or sampling settings." >&2
        exit 1
    fi
    [[ -f "$file" ]] || printf '%s\n' "$value" >"$file"
done

python evaluation/logicvista_eval.py infer \
    --model-path "$CKPT" --data-root "$DATA_ROOT" \
    --output "$RESULT_DIR/logicvista_predictions.json" \
    --start-index "$START_INDEX" --max-samples "$MAX_SAMPLES" \
    --enable-thinking --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
    --presence-penalty 1.5 --repetition-penalty 1 \
    --max-tokens "$MAX_TOKENS" --max-model-len "$MAX_MODEL_LEN" \
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --batch-size "$BATCH_SIZE" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --seed "$SEED" --resume

python evaluation/logicvista_eval.py score \
    --data-root "$DATA_ROOT" \
    --predictions "$RESULT_DIR/logicvista_predictions.json" \
    --output "$RESULT_DIR/logicvista_scored.json" \
    --metrics "$RESULT_DIR/logicvista_metrics.json" --overwrite

