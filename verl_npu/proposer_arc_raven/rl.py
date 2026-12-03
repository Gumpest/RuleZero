"""Proposer trajectories, outcome credit, and shared-policy batch utilities."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path


REJECTION_REWARDS = {
    "static": -0.9,
    "python": -0.85,
    "dsl": -0.8,
    "determinism": -0.75,
    "family": -0.7,
    "generator": -0.65,
    "answer": -0.6,
    "diversity": -0.55,
}


def save_trajectory(output, name, messages, sampling, trajectory, source_step):
    from .pipeline import _write_json_gz

    if trajectory["source_global_step"] != source_step:
        raise ValueError("proposer trajectory came from a different policy step")
    path = (output / "proposer_trajectories" / f"{name}.json.gz").resolve()
    record = {"version": 1, "trajectory_id": name, "messages": messages,
              "sampling": asdict(sampling), "enable_thinking": False, **trajectory}
    _write_json_gz(path, record)
    return {"trajectory_file": str(path), "trajectory_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@lru_cache(maxsize=256)
def load_trajectory(path, checksum):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError(f"proposer trajectory checksum mismatch: {path}")
    record = json.loads(gzip.decompress(payload))
    ids, mask, probs = (record[key] for key in ("response_ids", "response_mask", "rollout_log_probs"))
    if (record.get("version") != 1 or not record["prompt_ids"] or not ids
            or not len(ids) == len(mask) == len(probs)
            or any(value != 1 for value in mask) or not all(math.isfinite(value) for value in probs)):
        raise ValueError(f"invalid proposer trajectory: {path}")
    return record


@lru_cache(maxsize=4)
def load_solver_trajectory(path, checksum):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError(f"solver trajectory checksum mismatch: {path}")
    record = json.loads(gzip.decompress(payload))
    responses = record.get("responses", [])
    if record.get("version") != 1 or not record.get("prompt_ids") or not responses:
        raise ValueError(f"invalid solver trajectory: {path}")
    for response in responses:
        ids, mask, probs = (response.get(key, []) for key in (
            "response_ids", "response_mask", "rollout_log_probs"
        ))
        if (not ids or not len(ids) == len(mask) == len(probs)
                or any(value != 1 for value in mask)
                or not all(math.isfinite(value) for value in probs)):
            raise ValueError(f"invalid solver trajectory: {path}")
    return record


def candidate_reward(candidate, rejected, scores):
    """AZR outcome reward; None filters duplicates or unevaluated candidates."""
    if candidate["status"] == "parse_error":
        return -1.0
    if candidate["status"] != "ok":
        return None
    key = candidate["candidate_id"]
    if key in rejected:
        rejection = rejected[key]
        if rejection["error"].startswith("duplicate_"):
            return None
        stage = rejection.get("validation_stage")
        if stage in {"timeout", "infrastructure"}:
            return None
        return REJECTION_REWARDS.get(stage, -1.0)
    score = scores.get(key)
    if not score or score["status"] != "ok":
        return None
    n, k = int(score["samples"]), int(score["successes"])
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"invalid difficulty counts for {key}")
    p = k / n
    return 1 - p if 0 < k < n else -0.5


def export_groups(args):
    """Keep complete GRPO groups, including model failures, before frontier caps."""
    from .pipeline import _record_map, _write_json

    output = args.output_dir
    plans = _record_map(output / "plans.jsonl", "plan_id")
    candidates = _record_map(output / "raw_candidates.jsonl", "candidate_id")
    rejected = _record_map(output / "rejected_candidates.jsonl", "candidate_id")
    scores = _record_map(output / "difficulty.jsonl", "candidate_id")
    by_plan, by_condition = defaultdict(list), defaultdict(list)
    groups = []
    task = getattr(args, "task_type", "arc")

    def add_group(role, group_id, members, size):
        if len(members) != size or any(r is None or not row.get("trajectory_file") for row, r in members):
            return
        groups.append({"role": role, "uid": f"{task}:{role}:{group_id}", "samples": [
            {"trajectory_file": row["trajectory_file"], "trajectory_sha256": row["trajectory_sha256"],
             "reward": reward} for row, reward in members]})

    for row in sorted(candidates.values(), key=lambda row: row["candidate_id"]):
        by_plan[row["plan_id"]].append((row, candidate_reward(row, rejected, scores)))
    for plan_id, plan in sorted(plans.items()):
        children = by_plan[plan_id]
        add_group("coder", plan_id, children, args.programs_per_plan)
        reward = None
        if plan["status"] == "parse_error":
            reward = -1.0
        elif (plan["status"] == "ok" and len(children) == args.programs_per_plan
              and all(r is not None for _, r in children)):
            reward = sum(r for _, r in children) / args.programs_per_plan
        by_condition[plan_id // args.plans_per_group].append((plan, reward))
    for condition, members in sorted(by_condition.items()):
        add_group("planner", condition, members, args.plans_per_group)

    path = output / "proposer_train.json"
    _write_json(path, {"version": 1, "source_step": args.source_global_step, "groups": groups})
    return {"proposer_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "proposer_groups": {role: sum(g["role"] == role for g in groups) for role in ("planner", "coder")}}


def select_samples(path, checksum, source_step, budget, seed):
    """Select whole groups once per round, with equal trajectory budgets per role."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("proposer training index changed after round preparation")
    index = json.loads(payload)
    if index.get("version") != 1 or index["source_step"] != source_step:
        raise ValueError("proposer training index policy step mismatch")
    rng = random.Random(seed)
    selected = []
    for role in ("planner", "coder"):
        groups = [g for g in index["groups"] if g["role"] == role]
        rng.shuffle(groups)
        used = 0
        for group in groups:
            if used + len(group["samples"]) > budget // 2:
                continue
            records = [load_trajectory(s["trajectory_file"], s["trajectory_sha256"]) for s in group["samples"]]
            if any(r["source_global_step"] != source_step for r in records):
                raise ValueError("proposer trajectory policy step mismatch")
            # n is client fan-out, not a token sampling parameter; it may shrink on resume.
            sampling_keys = ("temperature", "top_p", "max_tokens")
            if any(r["prompt_ids"] != records[0]["prompt_ids"]
                   or any(r["sampling"][k] != records[0]["sampling"][k] for k in sampling_keys) for r in records):
                raise ValueError("proposer GRPO group contains different prompts or sampling parameters")
            selected.extend({**s, "uid": group["uid"], "role": role, "source_step": source_step,
                             "temperature": r["sampling"]["temperature"], "raw_prompt": r["messages"]}
                            for s, r in zip(group["samples"], records, strict=True))
            used += len(records)
        if used == 0:
            raise ValueError(f"no complete {role} GRPO groups fit the proposer batch; inspect generation/evaluation errors")
    return selected


def cached_prompts(samples):
    import numpy as np
    from verl import DataProto

    rows = [{"raw_prompt": s["raw_prompt"], "agent_name": "arc_cached_proposer", "extra_info": s,
             "reward_model": {"ground_truth": ""}, "data_source": f"arc_{s['role']}"}
            for s in samples]
    arrays = {}
    for key in rows[0]:
        arrays[key] = np.empty(len(rows), dtype=object)
        arrays[key][:] = [row[key] for row in rows]
    return DataProto(non_tensor_batch=arrays)


def merge_batches(solver, proposer, samples, budget):
    """Align metadata and inert-pad the proposer budget for distributed minibatches."""
    import numpy as np
    import torch
    from verl import DataProto
    from verl.protocol import pad_dataproto_to_divisor

    proposer.non_tensor_batch["uid"] = np.array([s["uid"] for s in samples], dtype=object)
    proposer.non_tensor_batch["arc_role"] = np.array([s["role"] for s in samples], dtype=object)
    proposer.batch["temperature"] = torch.tensor([s["temperature"] for s in samples], dtype=torch.float32)
    solver.non_tensor_batch["arc_role"] = np.full(len(solver), "solver", dtype=object)
    solver.batch["temperature"] = torch.full((len(solver),), solver.meta_info.pop("temperature"))
    proposer.meta_info = {}
    # RLHFDataset uses this placeholder to give prompt-only batches a row count.
    if "dummy_tensor" in solver.batch:
        solver.batch.pop("dummy_tensor")
    if set(solver.batch.keys()) != set(proposer.batch.keys()):
        raise ValueError(f"incompatible solver/proposer fields: {set(solver.batch.keys()) ^ set(proposer.batch.keys())}")
    proposer, padding = pad_dataproto_to_divisor(proposer, budget)
    if padding:
        proposer.batch["response_mask"][-padding:] = 0
        proposer.batch["rm_scores"][-padding:] = 0
        proposer.non_tensor_batch["arc_role"][-padding:] = "padding"
        proposer.non_tensor_batch["uid"][-padding:] = "padding"
    for key in solver.non_tensor_batch.keys() | proposer.non_tensor_batch.keys():
        for part in (solver, proposer):
            if key not in part.non_tensor_batch:
                part.non_tensor_batch[key] = np.full(len(part), None, dtype=object)
    # ARC accuracy/format fields describe solver outputs, not proposer programs.
    solver.meta_info["reward_extra_keys"] = []
    return DataProto.concat([solver, proposer])


def weight_proposer_advantages(batch, planner_weight, coder_weight, loss_agg_mode):
    """Mix planner and coder advantages by normalized relative weight."""
    import torch

    roles = batch.non_tensor_batch["arc_role"]
    mask = batch.batch["response_mask"]
    mass = mask.sum(-1) if loss_agg_mode == "token-mean" else (mask.sum(-1) > 0).float()
    weights = {"planner": planner_weight, "coder": coder_weight}
    indices = {role: torch.as_tensor(roles == role, device=mask.device) for role in weights}
    role_mass = {role: mass[index].sum() for role, index in indices.items()}
    total_mass, total_weight = sum(role_mass.values()), sum(weights.values())
    for role, weight in weights.items():
        if role_mass[role] > 0:
            batch.batch["advantages"][indices[role]] *= weight * total_mass / (role_mass[role] * total_weight)
