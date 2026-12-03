"""Hydra/Ray entry point for ARC self-evolution within one verl training task."""

from __future__ import annotations

import fcntl
import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import hydra
import ray
from omegaconf import OmegaConf, open_dict

from .evolve import ROOT, file_digest, fixed_validation, load_config
from .memory import digest
from .pipeline import DEFAULT_COMMON, _write_json
from .preflight import check_hf_checkpoint

PACKAGE_DIR = Path(__file__).resolve().parent


def configure(config, arc):
    """Derive shared settings once, rejecting incompatible experimental overrides."""
    arc.validate()
    if config.actor_rollout_ref.rollout.name != "vllm" or config.actor_rollout_ref.rollout.mode != "async":
        raise ValueError("ARC recipe requires the async vLLM rollout backend")
    if config.algorithm.adv_estimator != "grpo":
        raise ValueError("ARC training requires GRPO")
    if config.actor_rollout_ref.rollout.top_k != -1:
        raise ValueError("ARC trial solver and training require top_k=-1")
    if config.actor_rollout_ref.rollout.agent.default_agent_loop != "single_turn_agent":
        raise ValueError("ARC requires single_turn_agent as the default rollout loop")
    agent_loop_path = str(PACKAGE_DIR / "agent_loop.yaml")
    configured_agent_loop_path = config.actor_rollout_ref.rollout.agent.agent_loop_config_path
    if configured_agent_loop_path not in (None, agent_loop_path):
        raise ValueError("ARC recipe owns agent_loop_config_path")
    if not config.actor_rollout_ref.rollout.calculate_log_probs:
        raise ValueError("ARC training requires rollout log-probs")
    rollout = config.actor_rollout_ref.rollout
    actor = config.actor_rollout_ref.actor
    if rollout.logprobs_mode != "processed_logprobs":
        raise ValueError("ARC requires processed_logprobs to preserve sampling temperatures")
    if rollout.top_p != 1 or not math.isfinite(rollout.temperature) or rollout.temperature <= 0:
        raise ValueError("ARC training requires solver top_p=1 and a positive finite temperature")
    if rollout.n < 2:
        raise ValueError("solver GRPO requires rollout.n >= 2")
    if arc.pipeline.get("solver_samples", rollout.n) != rollout.n:
        raise ValueError("solver_samples must equal rollout.n for cached solver reuse")
    if arc.proposer_batch_size % (actor.ppo_mini_batch_size * rollout.n):
        raise ValueError("proposer_batch_size must be a multiple of ppo_mini_batch_size * rollout.n")
    if actor.loss_agg_mode not in {"token-mean", "seq-mean-token-mean"}:
        raise ValueError("ARC role weighting supports token-mean and seq-mean-token-mean")
    if config.algorithm.use_kl_in_reward:
        raise ValueError("ARC training uses actor KL loss, not KL-shaped outcome rewards")
    for name, default in (("planner_max_tokens", 4096), ("coder_max_tokens", 8192)):
        if not 0 < arc.pipeline.get(name, default) <= config.data.max_response_length:
            raise ValueError(f"{name} must fit data.max_response_length")
    if config.data.custom_cls.path or config.data.get("tool_config_path") or config.data.get("function_tool_path"):
        raise ValueError("ARC input matching requires the standard dataset without tool schemas")
    if config.data.truncation != "error" or not config.data.filter_overlong_prompts:
        raise ValueError("ARC requires strict prompt length filtering without truncation")
    if config.actor_rollout_ref.model.get("lora", {}).get("rank", 0) > 0:
        raise ValueError("ARC currently uses full model training")
    if config.data.get("gen_batch_size") not in (None, config.data.train_batch_size):
        raise ValueError("gen_batch_size must equal train_batch_size")
    required_solver_tasks = actor.ppo_mini_batch_size * arc.train_steps
    if arc.max_accepted < required_solver_tasks:
        raise ValueError("max_accepted cannot provide one unique cached task per solver training slot")
    output = Path(arc.output_dir)
    with open_dict(config):
        config.arc = asdict(arc)
        config.trainer.use_v1 = False
        config.transfer_queue.enable = False
        config.actor_rollout_ref.model.path = arc.initial_model
        config.trainer.total_epochs = 1
        config.trainer.total_training_steps = arc.rounds * arc.train_steps
        config.trainer.save_freq = arc.train_steps
        config.trainer.test_freq = arc.train_steps
        config.trainer.val_before_train = True
        config.trainer.default_local_dir = str(output / "checkpoints")
        config.trainer.validation_data_dir = str(output / "validation")
        config.trainer.default_hdfs_dir = None
        config.actor_rollout_ref.actor.checkpoint.async_save = False
        config.actor_rollout_ref.actor.shuffle = True
        config.algorithm.rollout_correction.bypass_mode = True
        config.data.train_files = []
        config.data.val_files = str(output / "validation.parquet")
        config.data.train_max_samples = -1
        config.data.val_max_samples = -1
        config.data.validation_shuffle = False
        config.data.image_patch_size = 16
        # datasets >= 4 also forks for num_proc=1. A Ray actor may already
        # have live Torch/tokenizer thread pools; filter in-process instead.
        config.data.filter_overlong_prompts_workers = None
        config.actor_rollout_ref.rollout.val_kwargs.n = 1
        config.actor_rollout_ref.rollout.val_kwargs.do_sample = False
        config.actor_rollout_ref.rollout.val_kwargs.temperature = 0
        config.actor_rollout_ref.rollout.agent.agent_loop_config_path = agent_loop_path


def experiment_protocol(config):
    settings = OmegaConf.to_container(config, resolve=True)
    # Transport details and resume selectors may change when a failed job is resubmitted.
    for name in ("arc_config", "ray_kwargs", "global_profiler"):
        settings.pop(name, None)
    for name in ("resume_mode", "resume_from_path", "device", "logger", "val_only"):
        settings["trainer"].pop(name, None)
    sources = list(PACKAGE_DIR.glob("*.py")) + [
        PACKAGE_DIR / "agent_loop.yaml",
        PACKAGE_DIR / "reward.py",
        ROOT / "examples/data_preprocess/arc_agi.py", ROOT / "examples/reward_function/arc_symbol_reward.py",
        ROOT / "verl/utils/project_paths.py",
        ROOT / "verl/utils/dataset/rl_dataset.py",
        ROOT / "verl/trainer/ppo/ray_trainer.py",
        Path(config.arc.pipeline.get("common_path", DEFAULT_COMMON)),
    ]
    tasks = config.arc.get("tasks", {})
    if "iraven_mesh" in tasks:
        from .raven_pipeline import validate_generator

        raven = {**config.arc.pipeline, **tasks["iraven_mesh"]}
        validate_generator(Path(raven["raven_generator_root"]), raven["raven_generator_commit"])
        generator = Path(raven["raven_generator_root"]) / "I-RAVEN"
        files = sorted(generator.glob("*.py"))
        if not files:
            raise FileNotFoundError(f"I-RAVEN-Mesh generator not found: {generator}")
        sources.extend(files)
    return {"settings": settings, "code_sha256": {
                str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): file_digest(p) for p in sources},
            "validation_sha256": file_digest(config.arc.val_file)}


def _protocol_for_resume_compare(protocol):
    """Remove operational settings that may safely change across resumes."""
    comparable = deepcopy(protocol)
    pipeline = comparable.get("settings", {}).get("arc", {}).get("pipeline", {})
    if isinstance(pipeline, dict):
        pipeline.pop("api_concurrency", None)
    return comparable


def record_experiment(output, protocol):
    """Called under the run lock; initialization failures have no training state."""
    manifest = output / "experiment.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous != protocol:
            startup_files = {".evolve.lock", "experiment.json", "validation.parquet",
                             "validation_lengths.json", ".mathvista_validation_input.tmp.parquet",
                             "startup_protocols"}
            resume_compatible = (
                _protocol_for_resume_compare(previous) == _protocol_for_resume_compare(protocol)
            )
            if not resume_compatible and any(path.name not in startup_files for path in output.iterdir()):
                raise ValueError("experiment configuration or code changed after startup; use a new output_dir")
            archive = output / "startup_protocols" / f"{digest(previous)}.json"
            _write_json(archive, previous)
            change = "resume-safe runtime configuration changed" if resume_compatible else "retrying initialization"
            print(f"[arc] {change}; previous protocol saved to {archive}", flush=True)
    _write_json(manifest, protocol)


@ray.remote(num_cpus=8)
class ArcTaskRunner:
    def run(self, config):
        from verl.trainer.main_ppo_v0 import BaseTaskRunner

        from .trainer import run_training

        arc = load_config(config.arc_config)
        configure(config, arc)
        output = Path(arc.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".evolve.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check_hf_checkpoint(Path(arc.initial_model))
            protocol = experiment_protocol(config)
            record_experiment(output, protocol)
            validation = fixed_validation(arc, arc.initial_model, config.data)
            import pyarrow.parquet as pq

            images = pq.read_table(validation, columns=["images"]).to_pylist()
            required_images = max(7, max(len(row["images"]) for row in images))
            available_images = OmegaConf.select(
                config, "actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt.image", default=0
            )
            if available_images < required_images:
                raise ValueError(f"rollout limit_mm_per_prompt.image must be at least {required_images}")
            OmegaConf.resolve(config)
            print(OmegaConf.to_yaml(config))
            run_training(BaseTaskRunner(), config)


@hydra.main(config_path="../verl/trainer/config", config_name="ppo_megatron_trainer", version_base=None)
def main(config):
    from verl.trainer.main_ppo import run_ppo
    from verl.utils.device import auto_set_device

    with open_dict(config):
        config.arc_config = config.get("arc_config", str(PACKAGE_DIR / "rsi_vlm.json"))
    auto_set_device(config)
    # Configure before Ray initialization too, so rollout determinism/runtime
    # options passed by run_ppo describe the same job as the remote runner.
    configure(config, load_config(config.arc_config))
    run_ppo(config, task_runner_class=ArcTaskRunner)


if __name__ == "__main__":
    main()
