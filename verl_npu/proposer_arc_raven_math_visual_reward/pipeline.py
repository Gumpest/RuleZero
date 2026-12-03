"""Round pipeline used by the train.sh + VerlClient training path."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import gzip
import hashlib
import json
import os
import platform
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .arc_scoring import EVALUATION_PROTOCOL, PROMPT_VERSION, bridging_reward, paired_rates, valid_visual_cache
from .barc_grounding import DEFAULT_BARC_ROOT
from .memory import TaskMemory
from .prompts import parse_candidate, parse_plan
from .sandbox import SandboxConfig, bubblewrap_available
from .task_adapters import (
    TASK_ARC,
    TASK_DYNAMATH,
    TASK_RAVEN,
    make_record,
    prompt_provider as build_task_prompt_provider,
    protocol_sources,
    quality_error,
    solver_exact as task_solver_exact,
    solver_messages as task_solver_messages,
    task_type,
)
from .verify import ValidationConfig, validate_candidate, visible_quality_error
from .verl_client import Sampling

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = DEFAULT_ROOT / "utils/modelzoo/Qwen3.5-9B"
DEFAULT_COMMON = DEFAULT_ROOT / "utils/datazoo/BARC/seeds/common.py"
REPAIRABLE_TASK_STAGES = {
    "static", "python", "dsl", "determinism", "family", "generator", "answer", "diversity",
    "renderer", "counterfactual",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
    return records


def _append_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_json_gz(path: Path, value: Any) -> None:
    """Atomically write compact gzip JSON for large token-level caches."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _record_map(path: Path, key: str) -> dict[Any, dict[str, Any]]:
    return {record[key]: record for record in _read_jsonl(path) if key in record}


def _check_protocol(output: Path, name: str, protocol: dict, data_file: str) -> None:
    path = output / f"{name}_protocol.json"
    if (output / data_file).exists() and (not path.exists() or json.loads(path.read_text()) != protocol):
        raise ValueError(f"{name} protocol changed; use a new output directory to avoid stale records")
    _write_json(path, protocol)


def _validator_sha256() -> str:
    """Hash every source file that defines verification semantics."""
    directory = Path(__file__).parent
    names = ("verify.py", "memory.py", "sandbox.py", "sandbox_worker.py")
    return hashlib.sha256(b"".join((directory / name).read_bytes() for name in names)).hexdigest()


async def generate(args: argparse.Namespace, client) -> dict[str, int]:
    from .rl import save_trajectory

    output = args.output_dir
    capture = getattr(args, "train_proposer", False)
    prompt_provider = build_task_prompt_provider(args)
    protocol = {
        "model": args.model, "model_path": args.model_path, "seed": args.seed,
        "run_id": args.run_id, "programs_per_plan": args.programs_per_plan,
        "planner_temperature": args.planner_temperature, "coder_temperature": args.coder_temperature,
        "planner_max_tokens": args.planner_max_tokens, "coder_max_tokens": args.coder_max_tokens,
        "top_p": args.top_p, "memory_file": str(args.memory_file),
        "plans_per_group": args.plans_per_group, "train_proposer": capture,
        "source_step": getattr(args, "source_global_step", None),
        **prompt_provider.protocol(),
    }
    _check_protocol(output, "generation", protocol, "raw_candidates.jsonl")
    raw_path = output / "raw_candidates.jsonl"
    plans_path = output / "plans.jsonl"
    latest = _record_map(raw_path, "candidate_id")
    # A malformed model output is a training sample, not a reason to resample.
    completed = latest if capture else {key: value for key, value in latest.items() if value.get("status") == "ok"}
    saved_plans = {int(key): value for key, value in _record_map(plans_path, "plan_id").items()}
    memory = TaskMemory(args.memory_file)
    planner_sampling = Sampling(args.planner_temperature, args.planner_max_tokens, args.top_p)
    coder_sampling_base = Sampling(args.coder_temperature, args.coder_max_tokens, args.top_p)
    num_plans = (args.num_candidates + args.programs_per_plan - 1) // args.programs_per_plan

    async def complete(packet, sampling, seed, names):
        if not capture:
            texts = await client.complete(packet.messages, sampling, seed=seed, enable_thinking=False)
            return [(text, {}) for text in texts]
        trajectories = await client.complete_with_trajectories(
            packet.messages, sampling, seed=seed, enable_thinking=False
        )
        return [(t["text"], save_trajectory(output, name, packet.messages, sampling, t, args.source_global_step))
                for name, t in zip(names, trajectories, strict=True)]

    async def one_plan(plan_id: int) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        condition = plan_id // args.plans_per_group
        context = memory.context(args.run_id, args.seed + condition)
        ids = [
            (variant, plan_id * args.programs_per_plan + variant)
            for variant in range(args.programs_per_plan)
            if plan_id * args.programs_per_plan + variant < args.num_candidates
        ]
        missing = [(variant, index) for variant, index in ids if f"cand_{index:07d}" not in completed]
        if not missing:
            return None, []
        plan_record = saved_plans.get(plan_id)
        plan: dict[str, Any] | None = plan_record.get("plan") if plan_record else None
        new_plan_record = None
        if capture and plan_record and plan is None:
            return None, [{"candidate_id": f"cand_{index:07d}", "plan_id": plan_id, "variant": variant,
                           "status": "planner_error", "error": plan_record["error"], "created_at": _now()}
                          for variant, index in missing]
        if plan is None:
            response, trajectory = None, {}
            try:
                planner_packet = prompt_provider.planner(condition, args.seed + condition, context)
                response, trajectory = (await complete(
                    planner_packet, planner_sampling, args.seed + plan_id, [f"plan_{plan_id:07d}"]
                ))[0]
                plan = parse_plan(response)
                new_plan_record = {
                    "plan_id": plan_id,
                    "status": "ok",
                    "plan": plan,
                    "response": response,
                    "created_at": _now(),
                    "parent_task_ids": [item["task_id"] for item in context],
                    "proposal_mode": prompt_provider.mode,
                    "retrieved_seed_ids": list(planner_packet.seed_ids),
                    "motif": planner_packet.motif,
                    "concept_lens": planner_packet.concept_lens,
                    **trajectory,
                }
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                records = [
                    {
                        "candidate_id": f"cand_{index:07d}",
                        "plan_id": plan_id,
                        "variant": variant,
                        "status": "planner_error",
                        "error": error,
                        "created_at": _now(),
                    }
                    for variant, index in missing
                ]
                return {"plan_id": plan_id, "status": "parse_error" if response is not None else "error",
                        "error": error, "response": response, **trajectory}, records
        coder_packet = None
        try:
            coder_sampling = Sampling(
                coder_sampling_base.temperature,
                coder_sampling_base.max_tokens,
                coder_sampling_base.top_p,
                n=len(missing),
            )
            coder_packet = prompt_provider.coder(plan, 0 if capture else missing[0][0])
            # A resumed JSONL append can leave a completed prefix of this group.
            coder_seed = args.seed + 1_000_000 + plan_id + (missing[0][0] if capture else 0)
            responses = await complete(coder_packet, coder_sampling, coder_seed,
                                       [f"cand_{index:07d}" for _, index in missing])
        except Exception as exc:
            responses = []
            api_error = f"{type(exc).__name__}: {exc}"
        records = []
        for position, (variant, index) in enumerate(missing):
            base = {
                "candidate_id": f"cand_{index:07d}",
                "plan_id": plan_id,
                "variant": variant,
                "plan": plan,
                "parent_task_ids": (plan_record or new_plan_record or {}).get("parent_task_ids", []),
                "retrieval": {
                    "planner_seed_ids": (plan_record or new_plan_record or {}).get(
                        "retrieved_seed_ids", []
                    ),
                    "coder_seed_ids": list(coder_packet.seed_ids) if coder_packet else [],
                    "motif": (plan_record or new_plan_record or {}).get("motif", ""),
                    "concept_lens": (plan_record or new_plan_record or {}).get(
                        "concept_lens", ""
                    ),
                },
                "generation": {
                    "proposal_mode": prompt_provider.mode,
                    "model": args.model,
                    "model_path": args.model_path,
                    "run_id": args.run_id,
                    "planner_sampling": asdict(planner_sampling),
                    "coder_sampling": asdict(coder_sampling_base),
                },
                "created_at": _now(),
            }
            if position >= len(responses):
                base.update(status="coder_api_error", error=locals().get("api_error", "server returned too few choices"))
            else:
                response, trajectory = responses[position]
                base.update(trajectory)
                base["response"] = response
                try:
                    description, code = parse_candidate(response)
                    base.update(status="ok", description=description, code=code)
                except Exception as exc:
                    base.update(status="parse_error", error=f"{type(exc).__name__}: {exc}")
            records.append(base)
        return new_plan_record, records

    tasks = [asyncio.create_task(one_plan(plan_id)) for plan_id in range(num_plans)]
    finished = 0
    for future in asyncio.as_completed(tasks):
        plan_record, records = await future
        if plan_record is not None:
            _append_jsonl(plans_path, [plan_record])
        _append_jsonl(raw_path, records)
        finished += len(records)
        if finished and (finished % 100 == 0 or finished == args.num_candidates - len(completed)):
            print(f"[generate] wrote {finished} new candidates", flush=True)
    all_records = _record_map(raw_path, "candidate_id")
    return {
        "requested": args.num_candidates,
        "records": len(all_records),
        "valid_code": sum(record.get("status") == "ok" for record in all_records.values()),
    }


async def repair(args: argparse.Namespace, client) -> dict[str, int]:
    """Rewrite rejected structured-task programs without changing first-pass artifacts."""
    if task_type(args) not in {TASK_RAVEN, TASK_DYNAMATH}:
        return {"targeted": 0, "records": 0, "valid_code": 0}

    if task_type(args) == TASK_RAVEN:
        from .raven_prompts import repair_messages
        prompt_name = "raven_prompts.py"
        repair_mode = "iraven_mesh_feedback_repair_v1"
    else:
        from .dynamath_prompts import repair_messages
        prompt_name = "dynamath_prompts.py"
        repair_mode = "dynamath_feedback_repair_v1"

    output = args.output_dir
    prompt_path = Path(__file__).with_name(prompt_name)
    _check_protocol(output, "repair", {
        "version": 1,
        "model": args.model,
        "model_path": args.model_path,
        "source_global_step": getattr(args, "source_global_step", None),
        "temperature": args.repair_temperature,
        "top_p": args.repair_top_p,
        "max_tokens": args.repair_max_tokens,
        "seed": args.seed,
        "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
    }, "repair_candidates.jsonl")
    raw = _record_map(output / "raw_candidates.jsonl", "candidate_id")
    rejected = _record_map(output / "rejected_candidates.jsonl", "candidate_id")
    repair_path = output / "repair_candidates.jsonl"
    existing = _read_jsonl(repair_path)
    completed = {record.get("parent_candidate_id") for record in existing}
    targets = [
        raw[candidate_id]
        for candidate_id in sorted(raw)
        if raw[candidate_id].get("status") == "ok"
        and candidate_id not in completed
        and rejected.get(candidate_id, {}).get("validation_stage") in REPAIRABLE_TASK_STAGES
    ]
    sampling = Sampling(args.repair_temperature, args.repair_max_tokens, args.repair_top_p)

    async def one(candidate: dict[str, Any]) -> dict[str, Any]:
        parent_id = candidate["candidate_id"]
        index = int(str(parent_id).rsplit("_", 1)[-1])
        base = {
            "candidate_id": f"repair1_{index:07d}",
            "parent_candidate_id": parent_id,
            "plan_id": candidate["plan_id"],
            "variant": candidate["variant"],
            "plan": candidate.get("plan", {}),
            "parent_task_ids": candidate.get("parent_task_ids", []),
            "created_at": _now(),
            "generation": {
                "proposal_mode": repair_mode,
                "model": args.model,
                "model_path": args.model_path,
                "run_id": args.run_id,
                "source_candidate_id": parent_id,
                "source_stage": rejected[parent_id]["validation_stage"],
                "sampling": asdict(sampling),
            },
        }
        try:
            response = (await client.complete(
                repair_messages(candidate, rejected[parent_id]),
                sampling,
                seed=args.seed + 3_000_000 + index,
                enable_thinking=False,
            ))[0]
            description, code = parse_candidate(response)
            base.update(
                status="ok",
                description=description or candidate.get("description", ""),
                code=code,
                response=response,
            )
        except Exception as exc:
            base.update(status="repair_error", error=f"{type(exc).__name__}: {exc}")
        return base

    finished = 0
    tasks = [asyncio.create_task(one(candidate)) for candidate in targets]
    for future in asyncio.as_completed(tasks):
        _append_jsonl(repair_path, [await future])
        finished += 1
        if finished and (finished % 100 == 0 or finished == len(tasks)):
            print(f"[repair:{task_type(args)}] wrote {finished}/{len(tasks)} rewrites", flush=True)
    records = _record_map(repair_path, "candidate_id")
    return {
        "targeted": len(completed) + len(targets),
        "records": len(records),
        "valid_code": sum(record.get("status") == "ok" for record in records.values()),
    }


def verify(args: argparse.Namespace) -> dict[str, int]:
    if task_type(args) == TASK_RAVEN:
        from .raven_pipeline import verify as verify_raven

        return verify_raven(args)
    if task_type(args) == TASK_DYNAMATH:
        from .dynamath_pipeline import verify as verify_dynamath

        return verify_dynamath(args)
    output = args.output_dir
    _check_protocol(output, "validation", {
        key: _jsonable(getattr(args, key)) for key in (
            "seed", "common_path", "sandbox", "train_pairs", "hidden_pairs",
            "max_grid_dim", "min_changed_pairs", "min_unique_inputs",
            "min_unique_outputs", "min_color_equivariance",
        )
    } | {"validator_sha256": _validator_sha256()}, "verified_tasks.jsonl")
    raw = [
        record
        for record in _record_map(output / "raw_candidates.jsonl", "candidate_id").values()
        if record.get("status") == "ok"
    ]
    verified_path = output / "verified_tasks.jsonl"
    rejected_path = output / "rejected_candidates.jsonl"
    completed = set(_record_map(verified_path, "candidate_id")) | set(_record_map(rejected_path, "candidate_id"))
    existing_verified = _read_jsonl(verified_path)
    memory = TaskMemory(args.memory_file)
    known = existing_verified + memory.previous(args.run_id)
    keys = ("program_hash", "structural_hash", "behavior_hash", "task_hash", "task_fingerprint")
    seen = {key: {item[key] for item in known if key in item} for key in keys}
    sandbox = SandboxConfig(
        common_path=args.common_path,
        mode=args.sandbox,
        timeout_seconds=args.sandbox_timeout,
        cpu_seconds=args.sandbox_cpu_seconds,
        memory_mb=args.sandbox_memory_mb,
    )
    validation = ValidationConfig(
        train_pairs=args.train_pairs,
        test_pairs=1,
        hidden_pairs=args.hidden_pairs,
        max_dim=args.max_grid_dim,
        min_changed_pairs=args.min_changed_pairs,
        min_unique_inputs=args.min_unique_inputs,
        min_unique_outputs=args.min_unique_outputs,
        min_color_equivariance=args.min_color_equivariance,
    )
    pending = [record for record in raw if record["candidate_id"] not in completed]

    def one(record: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        try:
            return validate_candidate(record, sandbox, validation, args.seed), None
        except Exception as exc:
            return record, f"{type(exc).__name__}: {exc}"

    accepted_new = 0
    rejected_new = 0
    with ThreadPoolExecutor(max_workers=args.verify_workers) as pool:
        futures = {pool.submit(one, record): record for record in pending}
        for future in as_completed(futures):
            record = futures[future]
            try:
                candidate, error = future.result()
            except Exception as exc:  # defensive: worker orchestration failure
                candidate, error = record, f"{type(exc).__name__}: {exc}"
            if error is None:
                reason = None
                for key in keys:
                    if candidate[key] in seen[key]:
                        reason = f"duplicate_{key}"
                        break
                if reason is None:
                    for key in keys:
                        seen[key].add(candidate[key])
                    _append_jsonl(verified_path, [candidate])
                    accepted_new += 1
                else:
                    error = reason
            if error is not None:
                _append_jsonl(
                    rejected_path,
                    [{"candidate_id": record["candidate_id"], "stage": "verify", "error": error}],
                )
                rejected_new += 1
            processed = accepted_new + rejected_new
            if processed and (processed % 100 == 0 or processed == len(pending)):
                print(f"[verify] processed {processed}/{len(pending)}, accepted {accepted_new}", flush=True)
    memory.update(_read_jsonl(verified_path), {}, args.run_id, args.model_path)
    return {
        "eligible_raw": len(raw),
        "verified_total": len(_read_jsonl(verified_path)),
        "accepted_new": accepted_new,
        "rejected_new": rejected_new,
    }


async def score(args: argparse.Namespace, client) -> dict[str, Any]:
    output = args.output_dir
    verified = _read_jsonl(output / "verified_tasks.jsonl")
    difficulty_path = output / "difficulty.jsonl"
    current_task = task_type(args)
    freedom_contract = None
    if current_task == TASK_DYNAMATH:
        from .dynamath_pipeline import audit_freedom_contract, solver_cohort

        freedom_contract = audit_freedom_contract(args)
        if (
            freedom_contract["eligible"] >= 100
            and not freedom_contract["effective_freedom_target_met"]
        ):
            raise RuntimeError(
                "effective Coder freedom is below the V3 gate: "
                f"observed={freedom_contract['effective_freedom']:.4f}, "
                f"required={freedom_contract['effective_freedom_target']:.4f}"
            )
        verified = solver_cohort(args)
    input_type = {
        TASK_ARC: EVALUATION_PROTOCOL,
        TASK_RAVEN: "iraven_mesh_multimodal",
        TASK_DYNAMATH: "dynamath_demo_query_multimodal",
    }[current_task]
    parser_type = {
        TASK_ARC: "arc_symbol_reward",
        TASK_RAVEN: "choice_reward",
        TASK_DYNAMATH: "boxed_integer_reward",
    }[current_task]
    protocol = {
        "version": 6 if current_task == TASK_ARC else 5, "model": args.model, "model_path": args.model_path,
        "source_global_step": getattr(args, "source_global_step", None),
        "temperature": args.solver_temperature, "top_p": args.solver_top_p,
        "max_tokens": args.solver_max_tokens, "samples": args.solver_samples,
        "enable_thinking": args.enable_thinking, "seed": args.seed,
        "task_type": current_task,
        "input": input_type,
        "parser": parser_type,
        "image_patch_size": args.image_patch_size,
        "mm_min_pixels": args.mm_min_pixels, "mm_max_pixels": args.mm_max_pixels,
        "input_code_sha256": hashlib.sha256(
            b"".join(path.read_bytes() for path in protocol_sources(args))
        ).hexdigest(),
    }
    if current_task == TASK_ARC:
        protocol.update(prompt_version=PROMPT_VERSION, modalities=["text", "visual"],
                        reward="4*a_v*max(a_t-a_v,0)", selection="0<a_v<1")
    _check_protocol(output, "solver", protocol, "difficulty.jsonl")
    latest = _record_map(difficulty_path, "task_id")

    def has_valid_trajectory(record: dict[str, Any]) -> bool:
        path = record.get("trajectory_file")
        checksum = record.get("trajectory_sha256")
        if not path or not checksum:
            return False
        cache_path = Path(path)
        if not cache_path.is_file():
            return False
        payload = cache_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != checksum:
            return False
        if current_task == TASK_ARC:
            try:
                return valid_visual_cache(json.loads(gzip.decompress(payload)), record["task_id"], args.solver_samples)
            except (ValueError, OSError):
                return False
        return True

    def terminal(record: dict[str, Any]) -> bool:
        if current_task == TASK_ARC:
            if (record.get("evaluation_protocol") != EVALUATION_PROTOCOL
                    or record.get("prompt_version") != PROMPT_VERSION):
                return False
            if record.get("status") == "ok" and paired_rates(record, args.solver_samples) is None:
                return False
        if record.get("status") == "ok":
            return not getattr(args, "require_trajectory_cache", False) or has_valid_trajectory(record)
        if record.get("status") == "timeout":
            return True
        if "timeout" in str(record.get("error", "")).lower():
            return True
        # Backward compatibility: older runs recorded per-sample timeouts as
        # partial, or whole-task SDK timeouts as api_error. Treat both as
        # terminal so timeout plays are never retried.
        return any(
            attempt.get("request_status") == "timeout"
            for attempt in record.get("attempts", [])
        )

    completed = {key: value for key, value in latest.items() if terminal(value)}
    indexed = list(enumerate(verified))
    pending = [
        (index, record)
        for index, record in indexed
        if record["task_id"] not in completed
    ]
    sampling = Sampling(args.solver_temperature, args.solver_max_tokens, args.solver_top_p, n=1)
    sample_gate = asyncio.Semaphore(args.api_concurrency)

    async def solve_sample(
        messages: list[dict[str, Any]], item: dict[str, Any], seed: int, sample_index: int, modality: str | None = None
    ) -> dict[str, Any]:
        try:
            # Start the wall-clock limit only after this sample reaches the
            # concurrency gate; queued samples should not time out while waiting.
            async with sample_gate:
                complete = (client.complete if modality == "text" else
                            getattr(client, "complete_with_trajectories", client.complete))
                batch = await asyncio.wait_for(complete(messages, sampling, seed=seed), timeout=args.solver_timeout)
            if not batch:
                raise RuntimeError("server returned no choices")
            completion = batch[0]
            trajectory = completion if isinstance(completion, dict) else None
            response = trajectory["text"] if trajectory is not None else completion
            exact, parsed, parse_error = task_solver_exact(args, response, item)
            result = {
                "sample_index": sample_index,
                "request_status": "ok",
                "exact": exact,
                "parsed": parsed,
                "parse_error": parse_error,
                "response": response,
            }
            if trajectory is not None:
                result["_trajectory"] = {key: trajectory[key] for key in (
                    "prompt_ids", "response_ids", "response_mask",
                    "rollout_log_probs", "stop_reason", "source_global_step",
                )}
            return result
        except asyncio.TimeoutError:
            error = f"solver sample exceeded {args.solver_timeout:g}s wall timeout"
            return {
                "sample_index": sample_index,
                "request_status": "timeout",
                "exact": False,
                "parsed": None,
                "parse_error": None,
                "response": "",
                "error": error,
            }
        except Exception as exc:
            request_status = (
                "timeout" if "timeout" in type(exc).__name__.lower() else "api_error"
            )
            return {
                "sample_index": sample_index,
                "request_status": request_status,
                "exact": False,
                "parsed": None,
                "parse_error": None,
                "response": "",
                "error": f"{type(exc).__name__}: {exc}",
            }

    async def score_branch(index: int, item: dict[str, Any], modality: str | None = None) -> dict[str, Any]:
        try:
            if modality is None:
                messages = await asyncio.to_thread(task_solver_messages, args, item)
            else:
                from .verl_client import solver_messages

                messages = await asyncio.to_thread(solver_messages, item["task"], modality=modality)
            attempts = await asyncio.gather(
                *(
                    solve_sample(
                        messages,
                        item,
                        args.seed + 2_000_000 + index * args.solver_samples + sample_index,
                        sample_index,
                        modality,
                    )
                    for sample_index in range(args.solver_samples)
                )
            )
            if modality is not None:
                for i, attempt in enumerate(attempts):
                    attempt.update(modality=modality, seed=args.seed + 2_000_000 + index * args.solver_samples + i)
            completed_samples = sum(attempt["request_status"] == "ok" for attempt in attempts)
            failed_samples = args.solver_samples - completed_samples
            timed_out_samples = sum(
                attempt["request_status"] == "timeout" for attempt in attempts
            )
            successes = sum(bool(attempt["exact"]) for attempt in attempts)
            if failed_samples == 0:
                status = "ok"
            elif timed_out_samples:
                status = "timeout"
            else:
                status = "partial"
            result = {
                "task_id": item["task_id"],
                "candidate_id": item["candidate_id"],
                "status": status,
                "successes": successes,
                "samples": args.solver_samples,
                "success_rate": successes / args.solver_samples,
                "completed_samples": completed_samples,
                "failed_samples": failed_samples,
                "attempts": attempts,
                "model": args.model,
                "model_path": args.model_path,
                "sampling": asdict(sampling),
                "solver_timeout": args.solver_timeout,
                "scored_at": _now(),
            }
            trajectories = [attempt.pop("_trajectory", None) for attempt in attempts]
            if modality != "text" and status == "ok" and all(trajectory is not None for trajectory in trajectories):
                prompt_ids = trajectories[0]["prompt_ids"]
                if any(trajectory["prompt_ids"] != prompt_ids for trajectory in trajectories):
                    raise ValueError("solver samples for one task used different prompt token IDs")
                source_step = getattr(args, "source_global_step", None)
                if source_step is not None and any(
                    trajectory["source_global_step"] != source_step for trajectory in trajectories
                ):
                    raise ValueError("solver trajectories came from an unexpected policy step")
                cache_path = (output / "solver_trajectories" / f"{item['task_id']}.json.gz").resolve()
                cache_record = {
                    "version": 1,
                    "task_id": item["task_id"],
                    "source_global_step": source_step,
                    "prompt_ids": prompt_ids,
                    "responses": [
                        {key: trajectory[key] for key in (
                            "response_ids", "response_mask", "rollout_log_probs", "stop_reason",
                        )}
                        for trajectory in trajectories
                    ],
                    "sampling": asdict(sampling),
                    "enable_thinking": args.enable_thinking,
                    "image_patch_size": args.image_patch_size,
                    "mm_min_pixels": args.mm_min_pixels,
                    "mm_max_pixels": args.mm_max_pixels,
                }
                if modality == "visual":
                    cache_record.update(modality="visual", prompt_version=PROMPT_VERSION,
                                        evaluation_protocol=EVALUATION_PROTOCOL)
                _write_json_gz(cache_path, cache_record)
                result["trajectory_file"] = str(cache_path)
                result["trajectory_sha256"] = hashlib.sha256(cache_path.read_bytes()).hexdigest()
                result["trajectory_source_step"] = cache_record["source_global_step"]
            return result
        except Exception as exc:
            return {
                "task_id": item["task_id"],
                "candidate_id": item["candidate_id"],
                "status": "api_error",
                "error": f"{type(exc).__name__}: {exc}",
                "scored_at": _now(),
            }

    async def one(index: int, item: dict[str, Any]) -> dict[str, Any]:
        if current_task != TASK_ARC:
            return await score_branch(index, item)
        # Equal sample counts/settings and paired seeds; only visual responses
        # capture training trajectories. Text requests never enter Solver PPO.
        visual, textual = await asyncio.gather(
            score_branch(index, item, "visual"), score_branch(index, item, "text")
        )
        statuses = {visual["status"], textual["status"]}
        status = ("ok" if statuses == {"ok"} else "timeout" if "timeout" in statuses
                  else "api_error" if "api_error" in statuses else "partial")
        # Preserve legacy top-level visual fields without duplicating long responses.
        result = {**visual, "status": status, "prompt_version": PROMPT_VERSION,
                  "evaluation_protocol": EVALUATION_PROTOCOL,
                  "modalities": {
                      "visual": {k: visual[k] for k in (
                          "status", "samples", "successes", "success_rate", "completed_samples", "failed_samples", "error"
                      ) if k in visual},
                      "text": textual,
                  }}
        rates = paired_rates(result, args.solver_samples)
        # Infrastructure failures must not be counted as wrong model answers.
        result.update(a_t=None, a_v=None, modality_gap=None, visual_bridging_reward=None)
        if rates is not None:
            a_t, a_v = rates
            result.update(a_t=a_t, a_v=a_v, modality_gap=a_t - a_v,
                          visual_bridging_reward=bridging_reward(a_t, a_v))
        return result

    # Keep DynaMath solver scoring aligned with the base proposer pipeline:
    # submit one task for every pending candidate, while api_concurrency bounds
    # the aggregate number of underlying generation requests.
    tasks = [asyncio.create_task(one(index, item)) for index, item in pending]
    done = 0
    fully_scored = 0
    timed_out = 0
    partial = 0
    task_errors = 0
    sample_ok = 0
    sample_timeouts = 0
    sample_api_errors = 0
    selected_ids = {str(item["task_id"]) for item in verified}
    async def record_result(result: dict[str, Any]) -> None:
        nonlocal done, fully_scored, timed_out, partial, task_errors
        nonlocal sample_ok, sample_timeouts, sample_api_errors
        _append_jsonl(difficulty_path, [result])
        done += 1
        status = result.get("status")
        fully_scored += int(status == "ok")
        timed_out += int(status == "timeout")
        partial += int(status == "partial")
        task_errors += int(status not in {"ok", "timeout", "partial"})
        attempts = result.get("attempts", [])
        if current_task == TASK_ARC:
            attempts = attempts + result.get("modalities", {}).get("text", {}).get("attempts", [])
        for attempt in attempts:
            request_status = attempt.get("request_status")
            sample_ok += int(request_status == "ok")
            sample_timeouts += int(request_status == "timeout")
            sample_api_errors += int(request_status == "api_error")
        if done % args.score_log_every == 0 or done == len(pending):
            print(
                f"[score] processed {done}/{len(pending)}, fully_scored {fully_scored}, "
                f"timed_out {timed_out}, partial {partial}, errors {task_errors}, "
                f"samples: ok {sample_ok}, timeout {sample_timeouts}, "
                f"api_error {sample_api_errors}",
                flush=True,
            )

    for future in asyncio.as_completed(tasks):
        await record_result(await future)
    records = [
        record
        for task_id, record in _record_map(difficulty_path, "task_id").items()
        if task_id in selected_ids
    ]
    return {
        "verified": len(verified),
        "scored": sum(record.get("status") == "ok" for record in records),
        "errors": sum(record.get("status") != "ok" for record in records),
        "frontier": sum(_is_frontier(args, record) for record in records),
        "freedom_contract": freedom_contract,
    }


def _is_frontier(args, record):
    if task_type(args) == TASK_ARC:
        rates = paired_rates(record, args.solver_samples)
        return rates is not None and 0 < rates[1] < 1
    return (record.get("status") == "ok"
            and args.frontier_min <= int(record.get("successes", -1)) <= args.frontier_max)


def _balanced_frontier(
    items: list[dict[str, Any]], limit: int, samples: int, max_per_family: int = 8,
    *, prefer_bridging: bool = False,
) -> list[dict[str, Any]]:
    """Round-robin capped families; ARC prefers larger visual bridging rewards."""
    target = samples / 2
    families: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        families.setdefault(item["family_id"], []).append(item)
    for values in families.values():
        if prefer_bridging:
            values.sort(key=lambda item: (-bridging_reward(*paired_rates(item["difficulty"], samples)), item["task_hash"]))
        else:
            values.sort(key=lambda item: (abs(item["difficulty"]["successes"] - target), item["task_hash"]))
        del values[max_per_family:]
    selected = []
    family_ids = sorted(families)
    while family_ids and len(selected) < limit:
        remaining = []
        for family_id in family_ids:
            if families[family_id] and len(selected) < limit:
                selected.append(families[family_id].pop(0))
            if families[family_id]:
                remaining.append(family_id)
        family_ids = remaining
    return selected


def _train_val_split(
    items: list[dict[str, Any]], val_fraction: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Deterministically hold out whole plan families when possible."""
    if not items or val_fraction == 0:
        return items, [], False
    if len(items) == 1:
        # Keeps a one-task smoke run trainable and is reported as a fallback.
        return items, items, True
    target = max(1, min(len(items) - 1, round(len(items) * val_fraction)))
    families: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        families.setdefault(item["family_id"], []).append(item)
    ordered = sorted(families, key=lambda value: hashlib.sha256(value.encode()).hexdigest())
    val_families: set[str] = set()
    val_count = 0
    for family_id in ordered:
        family_size = len(families[family_id])
        if val_count < target and val_count + family_size < len(items):
            val_families.add(family_id)
            val_count += family_size
    if not val_families:
        ordered_items = sorted(items, key=lambda item: item["task_hash"])
        val_ids = {item["task_id"] for item in ordered_items[:target]}
        train = [item for item in items if item["task_id"] not in val_ids]
        val = [item for item in items if item["task_id"] in val_ids]
        return train, val, True
    train = [item for item in items if item["family_id"] not in val_families]
    val = [item for item in items if item["family_id"] in val_families]
    return train, val, False


def _parquet_schema(pa):
    return pa.schema(
        [
            pa.field("data_source", pa.string()),
            pa.field("prompt", pa.list_(pa.struct([pa.field("role", pa.string()), pa.field("content", pa.string())]))),
            pa.field("images", pa.list_(pa.struct([pa.field("bytes", pa.binary())]))),
            pa.field("ability", pa.string()),
            pa.field(
                "reward_model",
                pa.struct([pa.field("style", pa.string()), pa.field("ground_truth", pa.string())]),
            ),
            pa.field(
                "extra_info",
                pa.struct(
                    [
                        pa.field("index", pa.int64()),
                        pa.field("split", pa.string()),
                        pa.field("task_id", pa.string()),
                        pa.field("family_id", pa.string()),
                        pa.field("task_hash", pa.string()),
                        pa.field("solver_successes", pa.int64()),
                        pa.field("solver_samples", pa.int64()),
                        pa.field("rollout_cache_path", pa.string()),
                        pa.field("rollout_cache_sha256", pa.string()),
                        pa.field("rollout_source_step", pa.int64()),
                    ]
                ),
            ),
        ]
    )


def export(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output_dir
    verified = _record_map(output / "verified_tasks.jsonl", "task_id")
    export_capacity = None
    if task_type(args) == TASK_DYNAMATH:
        from .dynamath_pipeline import export_capacity as dynamath_export_capacity
        from .dynamath_pipeline import solver_cohort

        selected = solver_cohort(args)
        verified = {str(item["task_id"]): item for item in selected}
        export_capacity = dynamath_export_capacity(args, selected)
    difficulty = _record_map(output / "difficulty.jsonl", "task_id")
    frontier = []
    easy = hard = score_errors = quality_rejected = 0
    for task_id, item in verified.items():
        if quality_error(args, item):
            quality_rejected += 1
            continue
        score_record = difficulty.get(task_id)
        if not score_record or score_record.get("status") != "ok":
            score_errors += 1
            continue
        if task_type(args) == TASK_ARC and paired_rates(score_record, args.solver_samples) is None:
            score_errors += 1
            continue
        successes = int(score_record["successes"])
        merged = {**item, "difficulty": score_record}
        if _is_frontier(args, score_record):
            frontier.append(merged)
        elif successes < (1 if task_type(args) == TASK_ARC else args.frontier_min):
            hard += 1
        else:
            easy += 1
    accepted = _balanced_frontier(
        frontier, args.max_accepted, args.solver_samples, args.max_per_family,
        prefer_bridging=task_type(args) == TASK_ARC,
    )
    if getattr(args, "require_trajectory_cache", False):
        missing = [item["task_id"] for item in accepted if not item["difficulty"].get("trajectory_file")]
        if missing:
            raise ValueError(f"{len(missing)} accepted tasks are missing reusable solver trajectories")
        for item in accepted:
            score_record = item["difficulty"]
            cache_path = Path(score_record["trajectory_file"])
            if not cache_path.is_file() or hashlib.sha256(cache_path.read_bytes()).hexdigest() != score_record.get(
                "trajectory_sha256"
            ):
                raise ValueError(f"solver trajectory cache is missing or corrupt: {cache_path}")
            if task_type(args) == TASK_ARC and not valid_visual_cache(
                json.loads(gzip.decompress(cache_path.read_bytes())), item["task_id"], args.solver_samples
            ):
                raise ValueError(f"ARC cache is not from the current visual protocol: {cache_path}")
    TaskMemory(args.memory_file).update(
        list(verified.values()),
        difficulty,
        args.run_id,
        args.model_path,
        compact=task_type(args) in {TASK_RAVEN, TASK_DYNAMATH},
    )
    accepted_path = output / "accepted_tasks.jsonl"
    _write_jsonl(accepted_path, accepted)

    train_items, val_items, split_fallback = _train_val_split(accepted, args.val_fraction)
    parquet_path = output / "accepted_train.parquet"
    val_parquet_path = output / "accepted_val.parquet"
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for parquet export: uv pip install pyarrow") from exc
    schema = _parquet_schema(pa)
    train_records = [make_record(args, item, index, "train") for index, item in enumerate(train_items)]
    val_records = [make_record(args, item, index, "val") for index, item in enumerate(val_items)]
    for records, path in ((train_records, parquet_path), (val_records, val_parquet_path)):
        temporary = path.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pylist(records, schema=schema), temporary)
        temporary.replace(path)
    warning = None
    if len(accepted) < args.min_accepted:
        frontier_rule = ("0<a_v<1 (paired ARC)" if task_type(args) == TASK_ARC
                         else f"{args.frontier_min}..{args.frontier_max}/{args.solver_samples}")
        warning = (f"only {len(accepted)} tasks met the strict {frontier_rule} frontier; "
                   "inspect rejections or generate more candidates")
        print(f"[export] WARNING: {warning}", file=sys.stderr)
    summary = {
        "accepted": len(accepted),
        "train": len(train_items),
        "val": len(val_items),
        "train_val_family_overlap": bool(
            {item["family_id"] for item in train_items} & {item["family_id"] for item in val_items}
        ),
        "split_fallback": split_fallback,
        "frontier_before_cap": len(frontier),
        "accepted_families": len({item["family_id"] for item in accepted}),
        "hard": hard,
        "easy": easy,
        "score_errors": score_errors,
        "quality_rejected": quality_rejected,
        "min_accepted_target": args.min_accepted,
        "max_accepted": args.max_accepted,
        "export_capacity": export_capacity,
        "warning": warning,
        "parquet": str(parquet_path),
        "val_parquet": str(val_parquet_path),
    }
    _write_json(output / "export_summary.json", summary)
    return summary


def _manifest(args: argparse.Namespace, stages: dict[str, Any]) -> None:
    manifest_path = args.output_dir / "manifest.json"
    try:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        previous = {}
    configuration = dict(previous.get("configuration", {}))
    configuration.update(
        {key: _jsonable(value) for key, value in vars(args).items() if key != "func"}
    )
    combined_stages = dict(previous.get("stages", {}))
    combined_stages.update(stages)
    manifest = {
        "version": 1,
        "updated_at": _now(),
        "command": args.command,
        "configuration": configuration,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "bubblewrap_available": bubblewrap_available(),
        },
        "stages": combined_stages,
    }
    _write_json(manifest_path, manifest)


def _add_shared(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", type=Path, default=Path("proposer_arc_raven_math_visual_reward/runs/qwen35_arc_mvp"))
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--memory-file", type=Path, help="shared task memory across rounds")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL), help="actual HF weights for provenance")
    parser.add_argument("--task-type", choices=(TASK_ARC, TASK_RAVEN, TASK_DYNAMATH), default=TASK_ARC)
    parser.add_argument(
        "--raven-generator-root",
        type=Path,
        default=DEFAULT_ROOT / "utils/I-RAVEN-Mesh",
    )
    parser.add_argument("--raven-generator-commit", default="2c2630f8ed1c5427c1bda2e196db61b7756be0ec")
    parser.add_argument("--raven-validation-seeds", type=int, default=4)
    parser.add_argument("--dynamath-demo-count", type=int, default=3)
    parser.add_argument("--dynamath-validation-seeds", type=int, default=4)
    parser.add_argument("--frontier-min", type=int, default=1)
    parser.add_argument("--frontier-max", type=int, default=6)


def _add_rollout(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mm-min-pixels", type=int, default=50176)
    parser.add_argument("--mm-max-pixels", type=int, default=180000)
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="in-memory policy identifier for provenance")
    parser.add_argument("--api-concurrency", type=int, default=16)
    parser.add_argument("--top-p", type=float, default=0.95)
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument("--enable-thinking", action="store_true", dest="enable_thinking", help="enable solver thinking")
    thinking.add_argument("--disable-thinking", action="store_false", dest="enable_thinking", help="disable solver thinking")
    parser.set_defaults(enable_thinking=True)


def _add_generate(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--num-candidates", type=int, default=2000)
    parser.add_argument("--programs-per-plan", type=int, default=4)
    parser.add_argument("--plans-per-group", type=int, default=1)
    parser.add_argument("--proposal-mode", choices=("native", "barc_v3"), default="native")
    parser.add_argument("--barc-root", type=Path, default=DEFAULT_BARC_ROOT)
    parser.add_argument("--barc-seed-sha256")
    parser.add_argument("--abstract-examples", type=int, default=3)
    parser.add_argument("--code-examples", type=int, default=2)
    parser.add_argument("--max-exemplar-chars", type=int, default=6500)
    parser.add_argument("--planner-temperature", type=float, default=0.9)
    parser.add_argument("--planner-max-tokens", type=int, default=4096)
    parser.add_argument("--coder-temperature", type=float, default=0.7)
    parser.add_argument("--coder-max-tokens", type=int, default=8192)


def _add_verify(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--common-path", type=Path, default=DEFAULT_COMMON)
    parser.add_argument("--sandbox", choices=("auto", "bwrap", "subprocess"), default="auto")
    parser.add_argument("--sandbox-timeout", type=float, default=30.0)
    parser.add_argument("--sandbox-cpu-seconds", type=int, default=20)
    parser.add_argument("--sandbox-memory-mb", type=int, default=2048)
    parser.add_argument("--verify-workers", type=int, default=8)
    parser.add_argument("--train-pairs", type=int, default=3)
    parser.add_argument("--hidden-pairs", type=int, default=4)
    parser.add_argument("--max-grid-dim", type=int, default=30)
    parser.add_argument("--min-changed-pairs", type=int, default=6)
    parser.add_argument("--min-unique-inputs", type=int, default=6)
    parser.add_argument("--min-unique-outputs", type=int, default=2)
    parser.add_argument("--min-color-equivariance", type=float, default=0.0)


def _add_repair(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--feedback-repair", action="store_true")
    parser.add_argument("--repair-temperature", type=float, default=0.3)
    parser.add_argument("--repair-top-p", type=float, default=1.0)
    parser.add_argument("--repair-max-tokens", type=int, default=8192)


def _add_score(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--image-patch-size", type=int, default=16)
    parser.add_argument("--solver-samples", type=int, default=8)
    parser.add_argument("--solver-temperature", type=float, default=1.0)
    parser.add_argument("--solver-top-p", type=float, default=1.0)
    parser.add_argument("--solver-max-tokens", type=int, default=49152)
    parser.add_argument(
        "--solver-timeout",
        type=float,
        default=1800.0,
        help="hard wall-clock timeout in seconds for each solver sample",
    )
    parser.add_argument(
        "--score-log-every",
        type=int,
        default=10,
        help="print score progress after this many completed tasks",
    )


def _add_export(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-per-family", type=int, default=8)
    parser.add_argument("--min-accepted", type=int, default=500)
    parser.add_argument("--max-accepted", type=int, default=1500)
    parser.add_argument("--val-fraction", type=float, default=0.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "verify", "repair", "score", "export", "all"):
        child = subparsers.add_parser(name)
        _add_shared(child)
        if name in {"generate", "repair", "score", "all"}:
            _add_rollout(child)
        if name in {"generate", "all"}:
            _add_generate(child)
        if name in {"verify", "all"}:
            _add_verify(child)
        if name in {"repair", "all"}:
            _add_repair(child)
        if name in {"score", "all"}:
            _add_score(child)
        if name in {"export", "all"}:
            _add_export(child)
        if name == "export":
            child.add_argument("--solver-samples", type=int, default=8)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    positive = [
        name
        for name in (
            "num_candidates",
            "programs_per_plan",
            "plans_per_group",
            "abstract_examples",
            "code_examples",
            "max_exemplar_chars",
            "solver_samples",
            "solver_timeout",
            "score_log_every",
            "verify_workers",
            "train_pairs",
            "max_per_family",
            "repair_max_tokens",
            "dynamath_validation_seeds",
            "dynamath_demo_count",
        )
        if hasattr(args, name) and getattr(args, name) <= 0
    ]
    if positive:
        raise SystemExit(f"these arguments must be positive: {', '.join(positive)}")
    if task_type(args) != TASK_ARC and hasattr(args, "frontier_max") and args.frontier_min > args.frontier_max:
        raise SystemExit("--frontier-min must be <= --frontier-max")
    if (
        task_type(args) != TASK_ARC
        and hasattr(args, "frontier_max")
        and hasattr(args, "solver_samples")
        and (
            getattr(args, "command", "") in {"export", "all"}
            or task_type(args) == TASK_DYNAMATH
        )
        and args.frontier_max > args.solver_samples
    ):
        raise SystemExit("--frontier-max cannot exceed --solver-samples")
    if hasattr(args, "max_accepted") and args.min_accepted > args.max_accepted:
        raise SystemExit("--min-accepted cannot exceed --max-accepted")
    if hasattr(args, "val_fraction") and not 0 <= args.val_fraction < 1:
        raise SystemExit("--val-fraction must be in [0, 1)")
    if hasattr(args, "repair_temperature") and args.repair_temperature <= 0:
        raise SystemExit("--repair-temperature must be positive")
    if hasattr(args, "repair_top_p") and not 0 < args.repair_top_p <= 1:
        raise SystemExit("--repair-top-p must be in (0, 1]")
    if task_type(args) == TASK_RAVEN and args.raven_validation_seeds < 2:
        raise SystemExit("--raven-validation-seeds must be at least 2")
    if task_type(args) == TASK_DYNAMATH:
        if getattr(args, "feedback_repair", False):
            raise SystemExit("DynaMath V3 disables feedback repair to preserve its semantic envelope")
        if args.dynamath_validation_seeds < 2:
            raise SystemExit("--dynamath-validation-seeds must be at least 2")
        if not 2 <= args.dynamath_demo_count <= 5:
            raise SystemExit("--dynamath-demo-count must be in [2, 5]")


def main(argv: list[str] | None = None, *, client=None) -> int:
    args = build_parser().parse_args(argv)
    args.run_id = args.run_id or str(args.output_dir.resolve())
    _validate_args(args)
    if args.command in {"generate", "repair", "score", "all"} and client is None:
        raise SystemExit(
            "generation, repair, and scoring require the VerlClient injected by proposer_arc_raven_math_visual_reward/train.sh"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock_paths = [args.output_dir / ".pipeline.lock"]
        if args.memory_file:
            args.memory_file.parent.mkdir(parents=True, exist_ok=True)
            lock_paths.append(args.memory_file.with_suffix(".lock"))
        for path in lock_paths:
            lock = stack.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stages: dict[str, Any] = {}
        if args.command in {"generate", "all"}:
            stages["generate"] = asyncio.run(generate(args, client))
        if args.command in {"verify", "all"}:
            stages["verify"] = verify(args)
        if args.command == "repair" or (
            args.command == "all"
            and task_type(args) in {TASK_RAVEN, TASK_DYNAMATH}
            and args.feedback_repair
        ):
            stages["repair"] = asyncio.run(repair(args, client))
            if args.command == "all":
                stages["verify_repair"] = verify(args)
        if args.command in {"score", "all"}:
            stages["score"] = asyncio.run(score(args, client))
        if args.command in {"export", "all"}:
            stages["export"] = export(args)
        _manifest(args, stages)
    print(json.dumps(stages, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
