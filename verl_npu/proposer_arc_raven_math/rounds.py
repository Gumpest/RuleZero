"""Round preparation and checkpointable batches for the standard PPO loop."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path

from . import pipeline
from .evolve import file_digest
from .rl import export_groups
from .task_adapters import TASK_ARC, TASK_DYNAMATH, TASK_RAVEN


def pipeline_args(
    config,
    training,
    processor,
    number,
    task_name=TASK_ARC,
    task_settings=None,
    output_dir=None,
    memory_file=None,
    accepted_quota=None,
):
    task_settings = task_settings or {"candidates": config.candidates}
    args = pipeline.build_parser().parse_args(["all"])
    for name, value in config.pipeline.items():
        setattr(args, name, value)
    for name, value in task_settings.items():
        if name != "candidates":
            setattr(args, name, value)
    args.common_path = Path(args.common_path)
    args.raven_generator_root = Path(args.raven_generator_root)
    args.task_type = task_name
    args.output_dir = Path(output_dir or (Path(config.output_dir) / f"round_{number:03d}"))
    args.memory_file = Path(memory_file or (Path(config.output_dir) / "task_memory.json"))
    args.run_id = f"{args.output_dir.resolve()}:{task_name}"
    args.seed = config.seed + (number - 1) * 100_000_000
    args.source_global_step = (number - 1) * config.train_steps
    args.require_trajectory_cache = True
    args.train_proposer = True
    args.plans_per_group = config.pipeline.get("plans_per_group", 4)
    args.top_p = config.pipeline.get("top_p", 1.0)
    # A model URI records the actual in-memory policy version; it is never loaded as an HF path.
    args.model = args.model_path = f"{config.initial_model}@step_{(number - 1) * config.train_steps}"
    args.num_candidates = task_settings["candidates"]
    args.min_accepted, args.max_accepted = accepted_quota or (
        config.min_accepted,
        config.max_accepted,
    )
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


def _proportional_quotas(total, candidates):
    """Allocate an integer cap by candidate ratio while keeping every task represented."""
    if total < len(candidates):
        raise ValueError("accepted quota must provide at least one row per active task")
    weight = sum(candidates.values())
    exact = {name: total * count / weight for name, count in candidates.items()}
    result = {name: int(value) for name, value in exact.items()}
    left = total - sum(result.values())
    order = sorted(candidates, key=lambda name: (-(exact[name] % 1), name))
    for name in order[:left]:
        result[name] += 1
    for empty in (name for name, value in result.items() if value == 0):
        donor = max(result, key=lambda name: (result[name] - exact[name], result[name], name))
        if result[donor] <= 1:
            raise ValueError("cannot represent every task in accepted quota")
        result[donor] -= 1
        result[empty] = 1
    return result


def _merge_parquet(paths, target):
    import pyarrow as pa
    import pyarrow.parquet as pq

    tables = [pq.read_table(path) for path in paths]
    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    temporary = target.with_suffix(".tmp")
    pq.write_table(table, temporary)
    temporary.replace(target)


def _smallest_normalized_targets(available, ratios):
    """Fit a requested integer ratio to the smallest normalized task dataset."""
    if set(available) != set(ratios):
        raise ValueError("available task counts and train_mix_ratio must have identical keys")
    scale = min(Fraction(available[name], ratios[name]) for name in ratios)
    selected = {
        name: (scale * ratios[name]).numerator // (scale * ratios[name]).denominator
        for name in ratios
    }
    return selected, scale


def _selection_seed(seed, round_number, task):
    material = f"train_mix_v1:{seed}:{round_number}:{task}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _merge_training_parquet(task_paths, target, ratios, seed, round_number):
    """Deterministically downsample accepted task datasets before merging them."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    tables = {task: pq.read_table(path) for task, path in task_paths.items()}
    available = {task: table.num_rows for task, table in tables.items()}
    selected, scale = _smallest_normalized_targets(available, ratios)
    selected_tables = []
    selection_seeds = {}
    for task, table in tables.items():
        task_seed = _selection_seed(seed, round_number, task)
        selection_seeds[task] = task_seed
        count = selected[task]
        if count < table.num_rows:
            indices = list(range(table.num_rows))
            random.Random(task_seed).shuffle(indices)
            # Keep source order after choosing the subset so the artifact is easy to audit.
            indices = sorted(indices[:count])
            table = table.take(pa.array(indices, type=pa.int64()))
        selected_tables.append(table)
    merged = pa.concat_tables(selected_tables) if len(selected_tables) > 1 else selected_tables[0]
    temporary = target.with_suffix(".tmp")
    pq.write_table(merged, temporary)
    temporary.replace(target)
    return {
        "algorithm": "smallest_normalized_v1",
        "ratio": dict(ratios),
        "available": available,
        "selected": selected,
        "normalization_scale": {
            "numerator": scale.numerator,
            "denominator": scale.denominator,
        },
        "selection_seeds": selection_seeds,
        "total_selected": sum(selected.values()),
    }


def _merge_proposer_indices(task_outputs, target, source_step):
    groups = []
    counts = {"planner": 0, "coder": 0}
    for task, output in task_outputs.items():
        index = json.loads((output / "proposer_train.json").read_text())
        if index.get("version") != 1 or index.get("source_step") != source_step:
            raise ValueError(f"{task} proposer index has incompatible provenance")
        for group in index["groups"]:
            item = dict(group)
            prefix = f"{task}:"
            if not item["uid"].startswith(prefix):
                item["uid"] = prefix + item["uid"]
            groups.append(item)
            counts[item["role"]] += 1
    pipeline._write_json(target, {"version": 1, "source_step": source_step, "groups": groups})
    return {
        "proposer_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "proposer_groups": counts,
    }


async def _prepare_task(args, client):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stages = {"generate": await pipeline.generate(args, client=client)}
    stages["verify"] = await asyncio.to_thread(pipeline.verify, args)
    if args.task_type in {TASK_RAVEN, TASK_DYNAMATH} and args.feedback_repair:
        stages["repair"] = await pipeline.repair(args, client=client)
        stages["verify_repair"] = await asyncio.to_thread(pipeline.verify, args)
    stages["score"] = await pipeline.score(args, client=client)
    stages["proposer"] = export_groups(args)
    stages["export"] = await asyncio.to_thread(pipeline.export, args)
    pipeline._manifest(args, stages)
    pipeline._write_json(args.output_dir / "memory_after.json", json.loads(args.memory_file.read_text()))
    return stages


async def prepare_round(config, training, processor, client, number):
    output = Path(config.output_dir) / f"round_{number:03d}"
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

    task_configs = config.task_configs()
    multi_layout = bool(config.tasks)
    candidates = {name: settings["candidates"] for name, settings in task_configs.items()}
    minimums = _proportional_quotas(config.min_accepted, candidates)
    maximums = _proportional_quotas(config.max_accepted, candidates)
    pipeline._write_json(output / "source.json", {"global_step": (number - 1) * config.train_steps})
    task_outputs = {}
    task_stages = {}
    for task, settings in task_configs.items():
        task_output = output / task if multi_layout else output
        memory_file = (
            Path(config.output_dir) / "task_memory" / f"{task}.json"
            if multi_layout
            else Path(config.output_dir) / "task_memory.json"
        )
        previous = (
            Path(config.output_dir) / f"round_{number - 1:03d}" / task / "memory_after.json"
            if multi_layout
            else Path(config.output_dir) / f"round_{number - 1:03d}" / "memory_after.json"
        )
        memory = json.loads(previous.read_text()) if number > 1 else {"version": 1, "tasks": {}}
        pipeline._write_json(memory_file, memory)
        args = pipeline_args(
            config,
            training,
            processor,
            number,
            task,
            settings,
            task_output,
            memory_file,
            (minimums[task], maximums[task]),
        )
        print(
            f"[{task}] round {number}/{config.rounds}: generating "
            f"{args.num_candidates} candidates with {args.model}",
            flush=True,
        )
        task_outputs[task] = task_output
        task_stages[task] = await _prepare_task(args, client)

    if multi_layout:
        train_mix = _merge_training_parquet(
            {task: path / "accepted_train.parquet" for task, path in task_outputs.items()},
            parquet,
            config.train_mix_ratios(),
            config.seed,
            number,
        )
        pipeline._write_json(output / "train_mix_summary.json", train_mix)
        _merge_parquet(
            [path / "accepted_val.parquet" for path in task_outputs.values()],
            output / "accepted_val.parquet",
        )
        proposer = _merge_proposer_indices(
            task_outputs, output / "proposer_train.json", (number - 1) * config.train_steps
        )
        export = {
            "train": train_mix["total_selected"],
            "val": sum(stage["export"]["val"] for stage in task_stages.values()),
            "by_task": {task: stage["export"] for task, stage in task_stages.items()},
            "train_mix": train_mix,
        }
        stages = {"tasks": task_stages, "proposer": proposer, "export": export}
    else:
        stages = task_stages[TASK_ARC]

    # Oversized solver prompts are rejected by VerlClient before generation, so
    # every accepted row has already passed the actual rollout length check.
    minimum = training.actor_rollout_ref.actor.ppo_mini_batch_size * config.train_steps
    if stages["export"]["train"] < minimum:
        raise ValueError(f"round {number}: {stages['export']['train']} accepted tasks; need {minimum}")
    pipeline._write_json(ready, {"source_step": (number - 1) * config.train_steps,
                                 "parquet_sha256": file_digest(parquet), **stages})
    print(f"[self-evolve] round {number}: ready for {config.train_steps} GRPO steps", flush=True)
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
