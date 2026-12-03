#!/usr/bin/env bash
# Entrypoint INSIDE the Ray platform job; never submits a nested Ray job.
set -euo pipefail
ARC_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ARC_REPO}"
export WORKING_DIR="${ARC_REPO}"
export VERL_TRAIN_MODULE=proposer_arc_raven_math_visual_reward.main_ppo
export VERL_LAUNCH_MODE=direct
export REWARD_FN_PATH="${ARC_REPO}/proposer_arc_raven_math_visual_reward/reward.py"
export CKPTS_DIR=${CKPTS_DIR:-"${ARC_REPO}/proposer_arc_raven_math_visual_reward/checkpoints/${exp_name:-rsi_vlm_arc_visual_reward}"}
# ArcTrainer generates and loads <output_dir>/round_NNN/accepted_train.parquet.
# No static train/validation file is needed here; rsi_vlm.json owns both.
export TRAIN_FILE='[]'
export TEST_FILE='[]'
export ppo_mini_batch_size=${ppo_mini_batch_size:-32}
export filter_overlong_prompts_workers=null
export gen_tp=${gen_tp:-1}
export exp_name=${exp_name:-rsi_vlm_arc_visual_reward}
export NNODES=${NNODES:-4}

# Dashboard URLs belong to job submission, not ray.init() inside this job.
export RAY_JOB_ADDRESS="${RAY_JOB_ADDRESS:-http://[fdbd:dc03:1:409::16]:9320}"
case "${RAY_ADDRESS:-}" in
    http://*|https://*)
        export RAY_JOB_ADDRESS="$RAY_ADDRESS"
        export RAY_ADDRESS=auto
        ;;
    *) export RAY_ADDRESS="${RAY_ADDRESS:-auto}" ;;
esac

LAUNCH=(
    bash "${ARC_REPO}/ray_platform_qwen3_5_9b_arc_megatron.sh"
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.image=15'
    '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_PXN_DISABLE="1"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.CUDA_DEVICE_MAX_CONNECTIONS="1"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NCCL_AVOID_RECORD_STREAMS="1"'
    '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG=INFO'
    "$@"
)
exec "${LAUNCH[@]}"

    # "arc": {
    #   "candidates": 0
    # },
