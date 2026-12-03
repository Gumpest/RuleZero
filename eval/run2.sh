#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BENCHMARKS=babyvision,wemath,mathverse,mmmu,perceptionbench,logicvista,mmmu_pro,marvel,mathvista,hallusionbench,visulogic,erqa,da2k,mmsi_bench,humanevalplus,mbppplus,livecodebench \
MODEL_PATH="${MODEL_PATH:-${SCRIPT_DIR}/../utils/modelzoo/Qwen3.5-9B}" \
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}" \
bash "${SCRIPT_DIR}/run_inference_base_model.sh"
