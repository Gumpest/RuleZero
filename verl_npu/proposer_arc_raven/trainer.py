"""ARC recipe: standard PPO updates with a round-aware prompt dataloader."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader

from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.utils import create_rl_dataset
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.ray_utils import get_event_loop

from .evolve import Config
from .pipeline import _write_json
from .rl import cached_prompts, merge_batches, select_samples, weight_proposer_advantages
from .rounds import RoundDataLoader, prepare_round
from .verl_client import VerlClient


class ArcTrainer(RayPPOTrainer):
    def _repeat_gen_batch(self, batch, repeat_times):
        repeated = super()._repeat_gen_batch(batch, repeat_times)
        names = repeated.non_tensor_batch.get("agent_name")
        if names is not None and np.all(names == "arc_cached_solver"):
            repeated.non_tensor_batch["extra_info"] = np.array([
                {**dict(info), "response_index": index % repeat_times}
                for index, info in enumerate(repeated.non_tensor_batch["extra_info"])
            ], dtype=object)
        return repeated

    def _prepare_training_batch(self, batch, metrics, timing_raw):
        source_step = self.global_steps - 1
        if source_step % self.arc.train_steps:
            return batch
        number = source_step // self.arc.train_steps + 1
        output = Path(self.arc.output_dir) / f"round_{number:03d}"
        ready = json.loads((output / "ready.json").read_text())
        samples = select_samples(output / "proposer_train.json", ready["proposer"]["proposer_sha256"],
                                 source_step, self.arc.proposer_batch_size, self.arc.seed + number)
        prompts, padding = pad_dataproto_to_divisor(
            cached_prompts(samples), self.config.actor_rollout_ref.rollout.agent.num_workers
        )
        prompts.meta_info["global_steps"] = self.global_steps
        # Replicas are asleep: this agent only loads tokens and precomputed rewards.
        proposer = self.async_rollout_manager.generate_sequences(prompts)
        proposer.non_tensor_batch.update(prompts.non_tensor_batch)
        proposer = unpad_dataproto(proposer, padding)
        timing_raw.update({f"proposer/{k}": v for k, v in proposer.meta_info.pop("timing", {}).items()})
        for role in ("planner", "coder"):
            rewards = [s["reward"] for s in samples if s["role"] == role]
            metrics[f"arc/{role}/samples"] = len(rewards)
            metrics[f"arc/{role}/reward"] = sum(rewards) / len(rewards)
        for key in batch.meta_info.get("reward_extra_keys", []):
            values = batch.non_tensor_batch[key]
            if key.endswith("_reward"):
                metrics[f"arc/solver/{key}"] = float(values.mean())
        return merge_batches(batch, proposer, samples, self.arc.proposer_batch_size)

    def _update_actor(self, batch):
        if "arc_role" not in batch.non_tensor_batch:
            return super()._update_actor(batch)
        roles = batch.non_tensor_batch["arc_role"]
        if not set(roles) <= {"solver", "planner", "coder", "padding"}:
            raise ValueError("unknown ARC role in actor batch")
        proposer = batch.select_idxs(roles != "solver")
        solver = batch.select_idxs(roles == "solver")
        mode = self.config.actor_rollout_ref.actor.loss_agg_mode
        weight_proposer_advantages(proposer, self.arc.planner_weight, self.arc.coder_weight, mode)
        proposer_output = super()._update_actor(proposer)
        solver_output = super()._update_actor(solver)
        solver_output.meta_info["metrics"].update({
            f"proposer/{key}": value for key, value in proposer_output.meta_info["metrics"].items()
        })
        return solver_output

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        self.arc = Config(**OmegaConf.to_container(self.config.arc, resolve=True))
        self.train_dataset = []  # No seed or validation rows are fed into training.
        self.val_dataset = val_dataset
        self.val_dataloader = StatefulDataLoader(
            val_dataset, batch_size=len(val_dataset), shuffle=False, num_workers=0, collate_fn=collate_fn
        )
        self.train_dataloader = RoundDataLoader(
            self.arc, self.config.data.train_batch_size, self._prepare_round, self._load_round, collate_fn,
            self.config.actor_rollout_ref.actor.ppo_mini_batch_size,
        )
        self.total_training_steps = len(self.train_dataloader)
        self.config.actor_rollout_ref.actor.optim.total_training_steps = self.total_training_steps + self.arc.rounds

    def _load_round(self, path):
        return create_rl_dataset(str(path), self.config.data, self.tokenizer, self.processor, is_train=True)

    def _prepare_round(self, number):
        # fit() has already synchronized actor weights before requesting a batch.
        # Preparation leaves replicas awake; training then reads both cached roles.
        ready = Path(self.arc.output_dir) / f"round_{number:03d}/ready.json"
        if not ready.exists() and self.global_steps - 1 != (number - 1) * self.arc.train_steps:
            raise ValueError("cannot regenerate a missing round from a different policy checkpoint")
        loop = get_event_loop()

        async def prepare():
            client = VerlClient(self.llm_server_manager.get_client(), self.tokenizer, self.processor,
                                self.config.data, self.arc.pipeline.get("api_concurrency", 16))
            try:
                return await prepare_round(self.arc, self.config, self.processor, client, number)
            finally:
                # Drain cancelled/timed-out requests before training can sleep or
                # update replicas. This does not sleep models or reload HF weights.
                await self.checkpoint_manager.abort_replicas()
                await self.checkpoint_manager.resume_generation_replicas()

        return loop.run_until_complete(prepare())

    def _load_checkpoint(self):
        super()._load_checkpoint()
        if self.global_steps == self.total_training_steps:
            self.train_dataloader.completed = self.global_steps
        if self.train_dataloader.completed != self.global_steps:
            raise ValueError("checkpoint is missing its matching ARC dataloader state")
        for source in Path(self.arc.output_dir).glob("round_*/source.json"):
            if json.loads(source.read_text())["global_step"] > self.global_steps:
                raise ValueError("round artifacts are newer than the checkpoint; use a new output_dir")

    def _val_metrics_update(self, data_sources, sample_uids, reward_extra_infos_dict, sample_turns):
        metrics = super()._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)
        exact = reward_extra_infos_dict["accuracy_reward"]
        if len(exact) != self.arc.expected_val_rows:
            raise ValueError(f"expected {self.arc.expected_val_rows} validation results, got {len(exact)}")
        accuracy = sum(exact) / len(exact)
        metrics["arc/validation_exact_accuracy"] = accuracy
        path = Path(self.arc.output_dir) / "validation_summary.json"
        summary = json.loads(path.read_text()) if path.exists() else {}
        summary[str(self.global_steps)] = {"tasks": len(exact), "exact_accuracy": accuracy}
        _write_json(path, summary)
        return metrics


def run_training(runner, config):
    """Reuse verl's worker/resource setup; only the trainer and data source differ."""
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils import hf_processor, hf_tokenizer
    from verl.utils.config import validate_config
    from verl.utils.fs import copy_to_local

    actor_cls, worker_group_cls = runner.add_actor_rollout_worker(config)
    runner.add_critic_worker(config)
    runner.add_reward_model_resource_pool(config)
    runner.add_teacher_model_resource_pool(config)
    runner.add_ref_policy_worker(config, actor_cls)
    validate_config(config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    local_path = copy_to_local(config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False))
    tokenizer = hf_tokenizer(local_path, trust_remote_code=True)
    processor = hf_processor(local_path, trust_remote_code=True, use_fast=True)
    val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor, is_train=False)
    if len(val_dataset) != config.arc.expected_val_rows:
        raise ValueError("training processor no longer retains the fixed validation set")
    trainer = ArcTrainer(
        config=config, tokenizer=tokenizer, processor=processor,
        role_worker_mapping=runner.role_worker_mapping, resource_pool_manager=runner.init_resource_pool_mgr(config),
        ray_worker_group_cls=worker_group_cls, val_dataset=val_dataset, collate_fn=collate_fn,
    )
    trainer.init_workers()
    trainer.fit()
