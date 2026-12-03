"""Round preparation and checkpointable batches for the standard PPO loop."""

from __future__ import annotations

import asyncio
import copy
import json
import random
from pathlib import Path

from . import pipeline
from .evolve import file_digest
from .rl import export_groups


def pipeline_args(config, training, processor, number):
    args = pipeline.build_parser().parse_args(["all"])
    for name, value in config.pipeline.items():
        setattr(args, name, value)
    args.common_path = Path(args.common_path)
    args.output_dir = Path(config.output_dir) / f"round_{number:03d}"
    args.memory_file = Path(config.output_dir) / "task_memory.json"
    args.run_id = f"{config.output_dir}/round_{number:03d}"
    args.seed = config.seed + (number - 1) * 100_000_000
    args.source_global_step = (number - 1) * config.train_steps
    args.require_trajectory_cache = True
    args.train_proposer = True
    args.plans_per_group = config.pipeline.get("plans_per_group", 4)
    args.top_p = config.pipeline.get("top_p", 1.0)
    # A model URI records the actual in-memory policy version; it is never loaded as an HF path.
    args.model = args.model_path = f"{config.initial_model}@step_{(number - 1) * config.train_steps}"
    args.num_candidates = config.candidates
    args.min_accepted, args.max_accepted = config.min_accepted, config.max_accepted
    args.val_fraction = 0
    args.solver_temperature = training.actor_rollout_ref.rollout.temperature
    args.solver_top_p = training.actor_rollout_ref.rollout.top_p
    args.solver_max_tokens = training.data.max_response_length
    args.enable_thinking = training.data.apply_chat_template_kwargs.enable_thinking
    args.image_patch_size = processor.image_processor.patch_size
    args.mm_min_pixels = training.data.mm_processor_kwargs.min_pixels
    args.mm_max_pixels = training.data.mm_processor_kwargs.max_pixels
    pipeline._validate_args(args)
    return args


async def prepare_round(config, training, processor, client, number):
    args = pipeline_args(config, training, processor, number)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    ready = output / "ready.json"
    parquet = output / "accepted_train.parquet"
    if ready.exists():
        record = json.loads(ready.read_text())
        if record.get("source_step") != (number - 1) * config.train_steps:
            raise ValueError(f"round {number} was prepared from a different policy step")
        if record["parquet_sha256"] != file_digest(parquet):
            raise ValueError(f"round {number} parquet changed after preparation")
        if record["proposer"]["proposer_sha256"] != file_digest(output / "proposer_train.json"):
            raise ValueError(f"round {number} proposer index changed after preparation")
        return parquet

    # Rebuild memory from the immediately preceding committed round. This also
    # prevents partially exported current-round records from feeding its planner.
    previous = Path(config.output_dir) / f"round_{number - 1:03d}/memory_after.json"
    memory = json.loads(previous.read_text()) if number > 1 else {"version": 1, "tasks": {}}
    pipeline._write_json(args.memory_file, memory)
    pipeline._write_json(output / "source.json", {"global_step": (number - 1) * config.train_steps})
    print(f"[arc] round {number}/{config.rounds}: generating with {args.model}", flush=True)
    stages = {"generate": await pipeline.generate(args, client=client)}
    stages["verify"] = await asyncio.to_thread(pipeline.verify, args)
    stages["score"] = await pipeline.score(args, client=client)
    stages["proposer"] = export_groups(args)
    stages["export"] = await asyncio.to_thread(pipeline.export, args)
    pipeline._manifest(args, stages)
    pipeline._write_json(output / "memory_after.json", json.loads(args.memory_file.read_text()))
    # Oversized solver prompts are rejected by VerlClient before generation, so
    # every accepted row has already passed the actual rollout length check.
    minimum = training.actor_rollout_ref.actor.ppo_mini_batch_size * config.train_steps
    if stages["export"]["train"] < minimum:
        raise ValueError(f"round {number}: {stages['export']['train']} accepted tasks; need {minimum}")
    pipeline._write_json(ready, {"source_step": (number - 1) * config.train_steps,
                                 "parquet_sha256": file_digest(parquet), **stages})
    print(f"[arc] round {number}: ready for {config.train_steps} GRPO steps", flush=True)
    return parquet


class RoundDataLoader:
    """Deterministic cached-solver batches without trajectory reuse.

    No preparation is prefetched across an update; proposer trajectories join
    only the first step of a round.
    """

    def __init__(self, config, batch_size, prepare, load_dataset, collate_fn, mini_batch_size=None):
        self.config = config
        self.batch_size = batch_size
        self.mini_batch_size = mini_batch_size or batch_size
        if batch_size % self.mini_batch_size:
            raise ValueError("train_batch_size must be divisible by ppo_mini_batch_size")
        self.prepare = prepare
        self.load_dataset = load_dataset
        self.collate_fn = collate_fn
        self.completed = 0
        self.round = None
        self.dataset = None
        self.source = None
        self.source_digest = None

    def __len__(self):
        return self.config.rounds * self.config.train_steps

    def __iter__(self):
        while self.completed < len(self):
            number = self.completed // self.config.train_steps + 1
            if self.round != number or self.dataset is None:
                source = Path(self.prepare(number))
                checksum = file_digest(source)
                if self.round == number and self.source_digest and checksum != self.source_digest:
                    raise ValueError("checkpoint round dataset changed")
                self.dataset = self.load_dataset(source)
                required = self.mini_batch_size * self.config.train_steps
                if len(self.dataset) < required:
                    raise ValueError(f"cached solver training needs {required} unique tasks; got {len(self.dataset)}")
                self.round, self.source, self.source_digest = number, str(source), checksum
            local_step = self.completed % self.config.train_steps
            indices = list(range(len(self.dataset)))
            random.Random(self.config.seed + number * 100_000_000).shuffle(indices)
            quanta = min(len(indices) // self.mini_batch_size,
                         self.config.train_steps * (self.batch_size // self.mini_batch_size))
            base, extra = divmod(quanta, self.config.train_steps)
            start = (local_step * base + min(local_step, extra)) * self.mini_batch_size
            size = (base + (local_step < extra)) * self.mini_batch_size
            selected = indices[start:start + size]
            rows = [copy.deepcopy(self.dataset[i]) for i in selected]
            for row in rows:
                if isinstance(row, dict):
                    row["agent_name"] = "arc_cached_solver"
            batch = self.collate_fn(rows)
            mode = "proposer update, then cached solver update" if local_step == 0 else "cached solver update"
            print(f"[arc] round {number} step {local_step + 1}/{self.config.train_steps}: {mode}", flush=True)
            # PPO saves its checkpoint after updating this batch.
            self.completed += 1
            yield batch

    def state_dict(self):
        return {"arc_version": 4, "completed": self.completed, "round": self.round,
                "source": self.source, "source_digest": self.source_digest}

    def load_state_dict(self, state):
        if state.get("arc_version") != 4 or not 0 <= state["completed"] <= len(self):
            raise ValueError("incompatible ARC dataloader checkpoint")
        if state["source"] and file_digest(state["source"]) != state["source_digest"]:
            raise ValueError("checkpoint round dataset changed")
        self.completed = state["completed"]
        self.round, self.source, self.source_digest = state["round"], state["source"], state["source_digest"]
        self.dataset = None
