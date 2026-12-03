#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${MODEL_PATH:-${SCRIPT_DIR}/../utils/modelzoo/Qwen3.5-4B}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
BENCHMARKS="${BENCHMARKS:-babyvision,hallusionbench,mathverse,mathvista,mmmu,mmstar,perceptionbench,wemath}"
DRY_RUN="${DRY_RUN:-0}"
ALLOW_UNSAFE_LOCAL_EXECUTION="${ALLOW_UNSAFE_LOCAL_EXECUTION:-1}"
MODE="${MODE:-all}"

usage() {
    cat <<'EOF'
Usage: ./run_inference_base_model.sh

Run one Hugging Face base-model directory against every selected benchmark.
Each benchmark uses one GPU. Tasks are assigned dynamically, so a GPU receives
another benchmark as soon as its current task finishes.

Environment variables:
  MODEL_PATH       Hugging Face model directory (default: ../utils/modelzoo/Qwen3.5-4B).
  GPU_IDS          Comma/space-separated GPU indices (default: 0 through 7).
  BENCHMARKS       Comma/space-separated benchmark list.
                   Supported: babyvision, bigcodebench, blink, chartqa, da2k,
                   dynamath, erqa, hallusionbench, humanevalplus, iraven_mesh,
                   livecodebench, logicvista, marvel, mathverse, mathvista,
                   mbppplus, mme_realworld, mmsi_bench, mmmu, mmmu_pro,
                   mmstar, mmvet, mmvp, oddgridbench, perceptionbench,
                   puzzlevqa, realworldqa, salbench, spatialiq, visfactor,
                   visnumbench, visulogic, wemath, zerobench_sub.
  LOG_ROOT         Launcher log directory. By default it is derived from the
                   resolved model name and path hash.
  MODE             Benchmark mode: all, infer, or score (default: all).
  DRY_RUN          Set to 1 to print the task queue without running inference.
  ALLOW_UNSAFE_LOCAL_EXECUTION
                   Code scoring mode: 1=local (default), 0=Bubblewrap required.
  MMMU_PRO_SETTING       MMMU-Pro setting (default: standard_10).
  MMMU_PRO_PROMPT_MODE   MMMU-Pro prompt mode: direct or cot (default: cot).
  MMMU_PRO_MAX_TOKENS    Optional MMMU-Pro generation limit.
  VISFACTOR_PROMPT_MODE  VisFactor prompt mode: vanilla or cot.
  VISFACTOR_MAX_TOKENS   Optional VisFactor generation limit.

Each benchmark runner chooses its own stable result name from MODEL_PATH. This
preserves its normal resume and sampling-validation behavior. Launcher stdout
and stderr are written to one log file per benchmark under LOG_ROOT.

Examples:
  DRY_RUN=1 ./run_inference_base_model.sh
  MODEL_PATH=/path/to/model GPU_IDS=0 ./run_inference_base_model.sh
  BENCHMARKS=mmmu,mathvista GPU_IDS=0,1 ./run_inference_base_model.sh
  MODE=score BENCHMARKS=humanevalplus ./run_inference_base_model.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi
if [[ $# -ne 0 ]]; then
    echo "This script accepts configuration through environment variables, not positional arguments." >&2
    usage >&2
    exit 1
fi
if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
    echo "DRY_RUN must be 0 or 1: $DRY_RUN" >&2
    exit 1
fi
if [[ "$ALLOW_UNSAFE_LOCAL_EXECUTION" != "0" && "$ALLOW_UNSAFE_LOCAL_EXECUTION" != "1" ]]; then
    echo "ALLOW_UNSAFE_LOCAL_EXECUTION must be 0 or 1." >&2
    exit 1
fi
case "$MODE" in
    all|infer|score) ;;
    *) echo "MODE must be all, infer, or score: $MODE" >&2; exit 1 ;;
esac
if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Model directory does not exist: $MODEL_PATH" >&2
    exit 1
fi
MODEL_PATH="$(realpath "$MODEL_PATH")"
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
    echo "Missing model config: $MODEL_PATH/config.json" >&2
    exit 1
fi
if [[ ! -f "$MODEL_PATH/model.safetensors.index.json" && ! -f "$MODEL_PATH/model.safetensors" ]]; then
    echo "Missing model weights under: $MODEL_PATH" >&2
    exit 1
fi

IFS=', ' read -r -a GPUS <<<"$GPU_IDS"
if [[ ${#GPUS[@]} -eq 0 ]]; then
    echo "GPU_IDS must contain at least one GPU index." >&2
    exit 1
fi
declare -A SEEN_GPUS=()
for gpu in "${GPUS[@]}"; do
    if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
        echo "GPU_IDS must contain only non-negative integers: $GPU_IDS" >&2
        exit 1
    fi
    if [[ -n "${SEEN_GPUS[$gpu]:-}" ]]; then
        echo "GPU_IDS contains a duplicate GPU: $gpu" >&2
        exit 1
    fi
    SEEN_GPUS[$gpu]=1
done

SUPPORTED_BENCHMARKS=" babyvision bigcodebench blink chartqa da2k dynamath erqa hallusionbench humanevalplus iraven_mesh livecodebench logicvista marvel mathverse mathvista mbppplus mme_realworld mmsi_bench mmmu mmmu_pro mmstar mmvet mmvp oddgridbench perceptionbench puzzlevqa realworldqa salbench spatialiq visfactor visnumbench visulogic wemath zerobench_sub "
IFS=', ' read -r -a REQUESTED_BENCHMARKS <<<"$BENCHMARKS"
if [[ ${#REQUESTED_BENCHMARKS[@]} -eq 0 ]]; then
    echo "BENCHMARKS must contain at least one benchmark." >&2
    exit 1
fi
BENCHMARK_LIST=()
declare -A SEEN_BENCHMARKS=()
for benchmark in "${REQUESTED_BENCHMARKS[@]}"; do
    benchmark="$(printf '%s' "$benchmark" | tr '[:upper:]' '[:lower:]')"
    if [[ "$SUPPORTED_BENCHMARKS" != *" $benchmark "* ]]; then
        echo "Unsupported benchmark: $benchmark" >&2
        echo "Supported benchmarks:${SUPPORTED_BENCHMARKS}" >&2
        exit 1
    fi
    if [[ -n "${SEEN_BENCHMARKS[$benchmark]:-}" ]]; then
        echo "BENCHMARKS contains a duplicate benchmark: $benchmark" >&2
        exit 1
    fi
    if [[ ! -x "${SCRIPT_DIR}/eval_${benchmark}.sh" ]]; then
        echo "Benchmark runner is missing or not executable: ${SCRIPT_DIR}/eval_${benchmark}.sh" >&2
        exit 1
    fi
    SEEN_BENCHMARKS[$benchmark]=1
    BENCHMARK_LIST+=("$benchmark")
done

MODEL_NAME="$(printf '%s' "$(basename "$MODEL_PATH")" | tr -cs 'A-Za-z0-9._-' '_')"
MODEL_HASH="$(printf '%s' "$MODEL_PATH" | sha256sum | cut -c1-10)"
LOG_ROOT="${LOG_ROOT:-${SCRIPT_DIR}/evaluation/launcher_logs/${MODEL_NAME}-${MODEL_HASH}}"

echo "Model:            $MODEL_PATH"
echo "Benchmarks:       ${BENCHMARK_LIST[*]}"
echo "GPUs:             ${GPUS[*]}"
echo "Tasks:            ${#BENCHMARK_LIST[@]}"
echo "Mode:             $MODE"
echo "Launcher logs:    $LOG_ROOT"
echo "Result naming:    benchmark runner defaults"
if [[ "$ALLOW_UNSAFE_LOCAL_EXECUTION" == "1" ]]; then
    echo "Code execution:   local without Bubblewrap (default)"
else
    echo "Code execution:   Bubblewrap required"
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo "Dynamic task queue:"
    for ((i = 0; i < ${#BENCHMARK_LIST[@]}; i++)); do
        printf '  %3d. %s\n' "$((i + 1))" "${BENCHMARK_LIST[$i]}"
    done
    echo "Dry run complete; no inference was started."
    exit 0
fi

mkdir -p "$LOG_ROOT"

prepare_benchmark_env() {
    local benchmark="$1"
    BENCHMARK_ENV=()
    case "$benchmark" in
        blink)
            BENCHMARK_ENV+=("SPLIT=${BLINK_SPLIT:-${SPLIT:-val}}")
            ;;
        dynamath)
            BENCHMARK_ENV+=(
                "TRIALS=${DYNAMATH_TRIALS:-${TRIALS:-1,2,3,4,5,6,7,8,9,10}}"
                "PARSE_MODE=${DYNAMATH_PARSE_MODE:-${PARSE_MODE:-official}}"
            )
            ;;
        mmmu_pro)
            BENCHMARK_ENV+=(
                "SETTING=${MMMU_PRO_SETTING:-${SETTING:-standard_10}}"
                "PROMPT_MODE=${MMMU_PRO_PROMPT_MODE:-${PROMPT_MODE:-cot}}"
            )
            if [[ -n "${MMMU_PRO_MAX_TOKENS:-}" ]]; then
                BENCHMARK_ENV+=("MAX_TOKENS=$MMMU_PRO_MAX_TOKENS")
            fi
            ;;
        visfactor)
            BENCHMARK_ENV+=("PROMPT_MODE=${VISFACTOR_PROMPT_MODE:-${PROMPT_MODE:-vanilla}}")
            if [[ -n "${VISFACTOR_MAX_TOKENS:-}" ]]; then
                BENCHMARK_ENV+=("MAX_TOKENS=$VISFACTOR_MAX_TOKENS")
            fi
            ;;
    esac
}

declare -A PID_GPU=()
declare -A PID_TASK_INDEX=()
FAILED_TASKS=()
NEXT_TASK=0
ACTIVE_TASKS=0
COMPLETED_TASKS=0
TOTAL_TASKS=${#BENCHMARK_LIST[@]}

launch_task() {
    local gpu="$1"
    local task_index="$NEXT_TASK"
    local benchmark="${BENCHMARK_LIST[$task_index]}"
    local runner="${SCRIPT_DIR}/eval_${benchmark}.sh"
    local log_file="${LOG_ROOT}/${benchmark}-${MODE}.log"
    local pid

    prepare_benchmark_env "$benchmark"
    echo "[GPU $gpu] Launching task $((task_index + 1))/$TOTAL_TASKS: $benchmark; log: $log_file"
    setsid env -u RUN_NAME \
        "${BENCHMARK_ENV[@]}" \
        CUDA_VISIBLE_DEVICES="$gpu" \
        TENSOR_PARALLEL_SIZE=1 \
        CKPT="$MODEL_PATH" \
        MODE="$MODE" \
        ALLOW_UNSAFE_LOCAL_EXECUTION="$ALLOW_UNSAFE_LOCAL_EXECUTION" \
        "$runner" >"$log_file" 2>&1 &
    pid=$!
    PID_GPU[$pid]="$gpu"
    PID_TASK_INDEX[$pid]="$task_index"
    NEXT_TASK=$((NEXT_TASK + 1))
    ACTIVE_TASKS=$((ACTIVE_TASKS + 1))
}

terminate_workers() {
    trap - INT TERM
    echo "Stopping active evaluation tasks..." >&2
    for pid in "${!PID_GPU[@]}"; do
        kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
    done
    for pid in "${!PID_GPU[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
    exit 130
}
trap terminate_workers INT TERM

for gpu in "${GPUS[@]}"; do
    if ((NEXT_TASK >= TOTAL_TASKS)); then
        break
    fi
    launch_task "$gpu"
done

while ((ACTIVE_TASKS > 0)); do
    finished_pid=""
    if wait -n -p finished_pid; then
        task_status=0
    else
        task_status=$?
    fi

    gpu="${PID_GPU[$finished_pid]}"
    task_index="${PID_TASK_INDEX[$finished_pid]}"
    benchmark="${BENCHMARK_LIST[$task_index]}"
    unset 'PID_GPU[$finished_pid]' 'PID_TASK_INDEX[$finished_pid]'
    ACTIVE_TASKS=$((ACTIVE_TASKS - 1))
    COMPLETED_TASKS=$((COMPLETED_TASKS + 1))

    if [[ $task_status -eq 0 ]]; then
        echo "[GPU $gpu] Completed ($COMPLETED_TASKS/$TOTAL_TASKS): $benchmark"
    else
        echo "[GPU $gpu] Failed with status $task_status ($COMPLETED_TASKS/$TOTAL_TASKS): $benchmark" >&2
        FAILED_TASKS+=("$benchmark (GPU $gpu, status $task_status)")
    fi

    if ((NEXT_TASK < TOTAL_TASKS)); then
        launch_task "$gpu"
    fi
done
trap - INT TERM

if [[ ${#FAILED_TASKS[@]} -ne 0 ]]; then
    echo "${#FAILED_TASKS[@]} of $TOTAL_TASKS tasks failed:" >&2
    printf '  - %s\n' "${FAILED_TASKS[@]}" >&2
    echo "Successful tasks remain available in their result directories and can be resumed." >&2
    exit 1
fi

echo "All $TOTAL_TASKS base-model benchmark evaluations completed successfully."
