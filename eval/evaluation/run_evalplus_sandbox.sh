#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OOD_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ALLOW_UNSAFE_LOCAL_EXECUTION="${ALLOW_UNSAFE_LOCAL_EXECUTION:-1}"

usage() {
    cat <<'EOF'
Usage: evaluation/run_evalplus_sandbox.sh score [evalplus_eval.py score arguments]

Required paths: --predictions, --sanitized-samples, --diagnostics, --output,
and --metrics. Output paths must share one directory. Scoring runs locally by
default. Set ALLOW_UNSAFE_LOCAL_EXECUTION=0 to require Bubblewrap; that mode
uses private staging and installs artifacts only after Bubblewrap succeeds.
EOF
}

if [[ $# -eq 0 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi
if [[ "$1" != "score" ]]; then
    echo "The EvalPlus sandbox runner only accepts the score command." >&2
    usage >&2
    exit 2
fi
if [[ "$ALLOW_UNSAFE_LOCAL_EXECUTION" != "0" && "$ALLOW_UNSAFE_LOCAL_EXECUTION" != "1" ]]; then
    echo "ALLOW_UNSAFE_LOCAL_EXECUTION must be 0 or 1." >&2
    exit 2
fi
export ALLOW_UNSAFE_LOCAL_EXECUTION
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python interpreter not found: $PYTHON_BIN" >&2
    exit 1
fi

BENCHMARK=""
DATA_PATH=""
PREDICTIONS_PATH=""
SANITIZED_PATH=""
DIAGNOSTICS_PATH=""
OUTPUT_PATH=""
METRICS_PATH=""
ARGS=("$@")
for ((index = 0; index < ${#ARGS[@]}; index++)); do
    case "${ARGS[$index]}" in
        --benchmark)
            index=$((index + 1)); BENCHMARK="${ARGS[$index]:-}" ;;
        --data-file)
            index=$((index + 1)); DATA_PATH="${ARGS[$index]:-}" ;;
        --predictions)
            index=$((index + 1)); PREDICTIONS_PATH="${ARGS[$index]:-}" ;;
        --sanitized-samples)
            index=$((index + 1)); SANITIZED_PATH="${ARGS[$index]:-}" ;;
        --diagnostics)
            index=$((index + 1)); DIAGNOSTICS_PATH="${ARGS[$index]:-}" ;;
        --output)
            index=$((index + 1)); OUTPUT_PATH="${ARGS[$index]:-}" ;;
        --metrics)
            index=$((index + 1)); METRICS_PATH="${ARGS[$index]:-}" ;;
    esac
done
if [[ -z "$BENCHMARK" || -z "$PREDICTIONS_PATH" || -z "$SANITIZED_PATH" || \
      -z "$DIAGNOSTICS_PATH" || -z "$OUTPUT_PATH" || -z "$METRICS_PATH" ]]; then
    echo "--benchmark and all input/output path arguments are required." >&2
    usage >&2
    exit 2
fi
case "$BENCHMARK" in
    humanevalplus)
        DATA_PATH="${DATA_PATH:-$OOD_ROOT/EvalPlus/data/HumanEvalPlus-v0.1.10.jsonl.gz}"
        ;;
    mbppplus)
        DATA_PATH="${DATA_PATH:-$OOD_ROOT/EvalPlus/data/MbppPlus-v0.2.0.jsonl.gz}"
        ;;
    *)
        echo "Unsupported EvalPlus benchmark: $BENCHMARK" >&2
        exit 2
        ;;
esac
if [[ ! -f "$DATA_PATH" ]]; then
    echo "EvalPlus data file does not exist: $DATA_PATH" >&2
    exit 1
fi
if [[ ! -f "$PREDICTIONS_PATH" ]]; then
    echo "Prediction file does not exist: $PREDICTIONS_PATH" >&2
    exit 1
fi
if [[ ! -f "${PREDICTIONS_PATH}.run.json" ]]; then
    echo "Prediction metadata does not exist: ${PREDICTIONS_PATH}.run.json" >&2
    exit 1
fi

mkdir -p \
    "$(dirname "$SANITIZED_PATH")" \
    "$(dirname "$DIAGNOSTICS_PATH")" \
    "$(dirname "$OUTPUT_PATH")" \
    "$(dirname "$METRICS_PATH")"
OUTPUT_DIR="$(realpath "$(dirname "$OUTPUT_PATH")")"
for candidate in "$SANITIZED_PATH" "$DIAGNOSTICS_PATH" "$METRICS_PATH"; do
    candidate_dir="$(realpath "$(dirname "$candidate")")"
    if [[ "$candidate_dir" != "$OUTPUT_DIR" ]]; then
        echo "All EvalPlus score outputs must share one result directory." >&2
        exit 2
    fi
done

OUTPUT_NAME="$(basename "$OUTPUT_PATH")"
METRICS_NAME="$(basename "$METRICS_PATH")"
SANITIZED_NAME="$(basename "$SANITIZED_PATH")"
DIAGNOSTICS_NAME="$(basename "$DIAGNOSTICS_PATH")"
SCORE_METADATA_NAME="${OUTPUT_NAME}.run.json"
declare -A OUTPUT_NAMES=()
for output_name in \
    "$OUTPUT_NAME" "$METRICS_NAME" "$SANITIZED_NAME" \
    "$DIAGNOSTICS_NAME" "$SCORE_METADATA_NAME"; do
    if [[ -n "${OUTPUT_NAMES[$output_name]:-}" ]]; then
        echo "EvalPlus output paths must have distinct filenames: $output_name" >&2
        exit 2
    fi
    OUTPUT_NAMES[$output_name]=1
done

if ! "$PYTHON_BIN" -c 'import evalplus, numpy, psutil, tree_sitter, tree_sitter_python' >/dev/null 2>&1; then
    echo "EvalPlus scoring dependencies are missing or broken." >&2
    echo "Run: python -m pip install -r evaluation/requirements-evalplus.txt" >&2
    exit 1
fi

cd "$OOD_ROOT"
if [[ "$ALLOW_UNSAFE_LOCAL_EXECUTION" == "1" ]]; then
    echo "WARNING: local code execution is enabled by default; Bubblewrap isolation is disabled." >&2
    echo "Set ALLOW_UNSAFE_LOCAL_EXECUTION=0 to require Bubblewrap." >&2
    exec "$PYTHON_BIN" "$SCRIPT_DIR/evalplus_eval.py" "$@"
fi
if ! command -v bwrap >/dev/null 2>&1; then
    echo "Bubblewrap (bwrap) is required for EvalPlus scoring." >&2
    echo "Scoring was not started. Install bwrap or restore local execution with ALLOW_UNSAFE_LOCAL_EXECUTION=1." >&2
    exit 1
fi

PYTHON_PATH="$(realpath "$(command -v "$PYTHON_BIN")")"
DATA_SOURCE="$(realpath "$DATA_PATH")"
PREDICTIONS_SOURCE="$(realpath "$PREDICTIONS_PATH")"
PREDICTIONS_METADATA_SOURCE="$(realpath "${PREDICTIONS_PATH}.run.json")"

# Keep untrusted writes away from the real result directory. Locating staging
# under that directory guarantees that each final rename stays on one
# filesystem and is atomic.
STAGING_DIR="$(mktemp -d "$OUTPUT_DIR/.evalplus-stage.XXXXXX")"
cleanup_staging() {
    rm -rf -- "$STAGING_DIR"
}
trap cleanup_staging EXIT

# Resume only from copies. A failed or hostile sandbox run cannot mutate the
# real result files, predictions, checkpoint.path, or neighboring benchmarks.
for existing_name in \
    "$OUTPUT_NAME" "$METRICS_NAME" "$SANITIZED_NAME" \
    "$DIAGNOSTICS_NAME" "$SCORE_METADATA_NAME"; do
    if [[ -f "$OUTPUT_DIR/$existing_name" ]]; then
        cp -p "$OUTPUT_DIR/$existing_name" "$STAGING_DIR/$existing_name"
    fi
done
mkdir -p "$STAGING_DIR/.evalplus-cache"

SANDBOX_ARGS=("${ARGS[@]}")
SAW_DATA_FILE=0
for ((index = 0; index < ${#SANDBOX_ARGS[@]}; index++)); do
    case "${SANDBOX_ARGS[$index]}" in
        --data-file)
            index=$((index + 1)); SANDBOX_ARGS[$index]="/sandbox-data/dataset.jsonl.gz"; SAW_DATA_FILE=1 ;;
        --predictions)
            index=$((index + 1)); SANDBOX_ARGS[$index]="/sandbox-input/predictions.jsonl" ;;
        --sanitized-samples)
            index=$((index + 1)); SANDBOX_ARGS[$index]="/sandbox-output/$SANITIZED_NAME" ;;
        --diagnostics)
            index=$((index + 1)); SANDBOX_ARGS[$index]="/sandbox-output/$DIAGNOSTICS_NAME" ;;
        --output)
            index=$((index + 1)); SANDBOX_ARGS[$index]="/sandbox-output/$OUTPUT_NAME" ;;
        --metrics)
            index=$((index + 1)); SANDBOX_ARGS[$index]="/sandbox-output/$METRICS_NAME" ;;
    esac
done
if [[ "$SAW_DATA_FILE" == "0" ]]; then
    SANDBOX_ARGS+=(--data-file /sandbox-data/dataset.jsonl.gz)
fi

# Bind only Python installation roots and site-package directories. Never
# expose / or a complete home/workspace directory to generated code.
mapfile -t PYTHON_ENV_PATHS < <(
    "$PYTHON_BIN" -c 'import site,sys; paths={sys.prefix,sys.base_prefix}; paths.update(site.getsitepackages()); paths.add(site.getusersitepackages()); print("\n".join(sorted(p for p in paths if p)))'
)

BWRAP_ARGS=(
    --unshare-net
    --unshare-ipc
    --unshare-uts
    --die-with-parent
    --new-session
    --cap-drop ALL
    --clearenv
)
declare -A BOUND_PATHS=()
add_read_only_path() {
    local source="$1"
    local destination="${2:-$1}"
    if [[ ! -e "$source" || -n "${BOUND_PATHS[$destination]:-}" ]]; then
        return
    fi
    BWRAP_ARGS+=(--ro-bind "$source" "$destination")
    BOUND_PATHS[$destination]=1
}

for system_path in /usr /bin /lib /lib64; do
    add_read_only_path "$system_path"
done
for python_path in "${PYTHON_ENV_PATHS[@]}"; do
    if [[ -e "$python_path" ]]; then
        add_read_only_path "$(realpath "$python_path")"
    fi
done
BWRAP_ARGS+=(--dir /etc)
add_read_only_path /etc/ld.so.cache
add_read_only_path /etc/localtime

BWRAP_ARGS+=(
    --dir /app
    --dir /app/evaluation
    --dir /app/EvalPlus
    --dir /sandbox-data
    --dir /sandbox-input
    --dir /sandbox-output
)
add_read_only_path "$SCRIPT_DIR/evalplus_eval.py" /app/evaluation/evalplus_eval.py
add_read_only_path "$SCRIPT_DIR/eval_common.py" /app/evaluation/eval_common.py
add_read_only_path "$OOD_ROOT/EvalPlus/manifest.json" /app/EvalPlus/manifest.json
add_read_only_path "$DATA_SOURCE" /sandbox-data/dataset.jsonl.gz
add_read_only_path "$PREDICTIONS_SOURCE" /sandbox-input/predictions.jsonl
add_read_only_path "$PREDICTIONS_METADATA_SOURCE" /sandbox-input/predictions.jsonl.run.json

CONTROLLED_PYTHONPATH=""
for python_path in "${PYTHON_ENV_PATHS[@]}"; do
    if [[ -d "$python_path" ]]; then
        if [[ -n "$CONTROLLED_PYTHONPATH" ]]; then
            CONTROLLED_PYTHONPATH+=":"
        fi
        CONTROLLED_PYTHONPATH+="$(realpath "$python_path")"
    fi
done

# The host-tested namespace combination deliberately does not unshare user,
# PID, or cgroup namespaces. The private staging mount is the only writable
# host path and is mounted after all read-only inputs.
BWRAP_ARGS+=(
    --dev /dev
    --proc /proc
    --tmpfs /tmp
    --bind "$STAGING_DIR" /sandbox-output
    --setenv EVALPLUS_SANDBOX_ACTIVE 1
    --setenv HOME /tmp
    --setenv TMPDIR /tmp
    --setenv XDG_CACHE_HOME /sandbox-output/.evalplus-cache
    --setenv PYTHONDONTWRITEBYTECODE 1
    --setenv PYTHONPATH "$CONTROLLED_PYTHONPATH"
    --setenv PATH /usr/local/bin:/usr/bin:/bin
    --setenv LANG C.UTF-8
    --chdir /app
)

if bwrap "${BWRAP_ARGS[@]}" -- \
    "$PYTHON_PATH" /app/evaluation/evalplus_eval.py "${SANDBOX_ARGS[@]}"; then
    :
else
    status=$?
    echo "EvalPlus sandbox failed; real result files were left unchanged." >&2
    exit "$status"
fi

for required_name in \
    "$SANITIZED_NAME" "$DIAGNOSTICS_NAME" "$METRICS_NAME" \
    "$OUTPUT_NAME" "$SCORE_METADATA_NAME"; do
    if [[ ! -f "$STAGING_DIR/$required_name" ]]; then
        echo "Sandbox succeeded but did not produce $required_name; nothing was installed." >&2
        exit 1
    fi
done

# Install each complete artifact with a same-filesystem atomic rename. The
# official result is the final completion marker. If installation is
# interrupted earlier, matching metadata without a result safely resumes the
# official evaluation; a result is never exposed without its metadata.
for install_name in "$SANITIZED_NAME" "$DIAGNOSTICS_NAME" "$METRICS_NAME" "$SCORE_METADATA_NAME" "$OUTPUT_NAME"; do
    if [[ -f "$STAGING_DIR/$install_name" ]]; then
        mv -f "$STAGING_DIR/$install_name" "$OUTPUT_DIR/$install_name"
    fi
done
echo "Installed verified EvalPlus score artifacts in: $OUTPUT_DIR"
