"""Verification and task materialization for policy-generated visual math."""

from __future__ import annotations

import ast
import hashlib
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .dynamath_dsl import rule_family, semantic_family
from .dynamath_prompts import (
    FREE_SEMANTIC_AXES,
    FREEDOM_SCORE,
    choice_ranks,
    contract_error,
    design_envelope,
    plan_contract_error,
)
from .dynamath_sandbox import (
    DynaMathProgramError,
    DynaMathSandboxConfig,
    run_dynamath_program,
)
from .memory import TaskMemory, digest, structural_hash
from .sandbox import UnsafeCode


DEDUP_KEYS = (
    "program_hash",
    "structural_hash",
    "behavior_hash",
    "task_hash",
    "task_fingerprint",
)
EFFECTIVE_FREEDOM_TARGET = 0.48


def _source_hash(code: str) -> str:
    try:
        value = ast.dump(ast.parse(code), annotate_fields=True, include_attributes=False)
    except SyntaxError:
        value = code.strip()
    return hashlib.sha256(value.encode()).hexdigest()


def validator_digest() -> str:
    directory = Path(__file__).parent
    names = (
        "dynamath_pipeline.py",
        "dynamath_prompts.py",
        "dynamath_dsl.py",
        "dynamath_render.py",
        "dynamath_sandbox.py",
        "dynamath_sandbox_worker.py",
    )
    return hashlib.sha256(b"".join((directory / name).read_bytes() for name in names)).hexdigest()


def _conditional_normalized_entropy(groups: dict[tuple, Counter[int]]) -> float:
    """Measure model choice entropy after conditioning on the offered menu."""

    total = sum(sum(counts.values()) for counts in groups.values())
    if total == 0:
        return 0.0
    weighted = 0.0
    for menu, counts in groups.items():
        observations = sum(counts.values())
        if observations == 0 or len(menu) <= 1:
            continue
        entropy = 0.0
        for count in counts.values():
            probability = count / observations
            entropy -= probability * math.log(probability)
        weighted += observations / total * entropy / math.log(len(menu))
    return weighted


def _plans_per_group(args: Any) -> int:
    """Recover generation grouping when audit is run as a standalone command."""

    value = getattr(args, "plans_per_group", None)
    if value is not None:
        return int(value)
    output_dir = getattr(args, "output_dir", None)
    if output_dir is None:
        return 1
    protocol_path = Path(output_dir) / "generation_protocol.json"
    if protocol_path.exists():
        import json

        return int(json.loads(protocol_path.read_text(encoding="utf-8"))["plans_per_group"])
    return 1


def audit_freedom_contract(args: Any) -> dict[str, Any]:
    """Audit the declared and observed V3 3/5 Coder-freedom contract."""

    from .pipeline import _read_jsonl, _write_json, _write_jsonl

    output = Path(args.output_dir)
    verified = _read_jsonl(output / "verified_tasks.jsonl")
    group_size = _plans_per_group(args)
    audit: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    violation_counts: Counter[str] = Counter()
    value_histograms = {field: Counter() for field in FREE_SEMANTIC_AXES}
    rank_histograms = {field: Counter() for field in FREE_SEMANTIC_AXES}
    conditional_rank_groups: dict[str, dict[tuple, Counter[int]]] = {
        field: {} for field in FREE_SEMANTIC_AXES
    }
    choice_rank_tuples: Counter[str] = Counter()
    locked_histograms = {
        field: Counter() for field in ("topic", "value_band", "palette", "layout")
    }

    for item in verified:
        try:
            condition = int(item["plan_id"]) // group_size
            envelope = design_envelope(condition, int(args.seed) + condition)
            plan_problem = plan_contract_error(item.get("plan", {}), envelope)
            spec_problem = contract_error(item.get("spec", {}), envelope)
            error = plan_problem or spec_problem
        except Exception as exc:
            envelope = None
            error = f"audit error: {type(exc).__name__}: {exc}"

        record: dict[str, Any] = {
            "task_id": str(item.get("task_id", "")),
            "candidate_id": str(item.get("candidate_id", "")),
            "plan_id": item.get("plan_id"),
            "eligible": error is None,
            "error": error,
        }
        if error is None and envelope is not None:
            ranks = choice_ranks(item["spec"], envelope)
            record["choice_ranks"] = ranks
            eligible.append({
                "task_id": item["task_id"],
                "candidate_id": item["candidate_id"],
                "plan_id": item["plan_id"],
                "choice_ranks": ranks,
            })
            for field in FREE_SEMANTIC_AXES:
                value_histograms[field][str(item["spec"][field])] += 1
                rank_histograms[field][str(ranks[field])] += 1
                menu = tuple(envelope["choices"][field])
                conditional_rank_groups[field].setdefault(menu, Counter())[ranks[field]] += 1
            choice_rank_tuples["/".join(str(ranks[field]) for field in FREE_SEMANTIC_AXES)] += 1
            for field in locked_histograms:
                locked_histograms[field][str(item["spec"][field])] += 1
        else:
            violation_counts[str(error)] += 1
        audit.append(record)

    order = lambda item: (
        int(item["plan_id"]) if item.get("plan_id") is not None else -1,
        item["candidate_id"],
        item["task_id"],
    )
    audit.sort(key=order)
    eligible.sort(key=order)
    audit_path = output / "freedom_contract_audit.jsonl"
    selection_path = output / "solver_eligible_v3.jsonl"
    axis_agency = {
        field: _conditional_normalized_entropy(conditional_rank_groups[field])
        for field in FREE_SEMANTIC_AXES
    }
    effective_freedom = sum(axis_agency.values()) / 5
    ordered_ids = "\n".join(item["task_id"] for item in eligible).encode()
    ordered_ids_sha256 = hashlib.sha256(ordered_ids).hexdigest()
    score_protocol_path = output / "score_selection_protocol.json"
    if score_protocol_path.exists() and (output / "difficulty.jsonl").exists():
        import json

        frozen = json.loads(score_protocol_path.read_text(encoding="utf-8"))
        if frozen.get("ordered_task_ids_sha256") != ordered_ids_sha256:
            raise ValueError(
                "ordered V3 Solver cohort changed; use a new output directory"
            )
    _write_jsonl(audit_path, audit)
    _write_jsonl(selection_path, eligible)
    summary = {
        "contract": "dynamath_v3_semantic_freedom",
        "freedom_score": FREEDOM_SCORE,
        "declared_freedom": 3 / 5,
        "effective_freedom": effective_freedom,
        # 0.60 is the declared three-of-five ceiling.  Requiring 80% of that
        # ceiling rejects menu collapse while allowing genuine preferences.
        "effective_freedom_target": EFFECTIVE_FREEDOM_TARGET,
        "effective_freedom_target_met": effective_freedom >= EFFECTIVE_FREEDOM_TARGET,
        "conditional_choice_entropy": axis_agency,
        "verified": len(verified),
        "eligible": len(eligible),
        "rejected": len(verified) - len(eligible),
        "violation_counts": dict(sorted(violation_counts.items())),
        "free_axis_value_histograms": {
            field: dict(sorted(values.items())) for field, values in value_histograms.items()
        },
        "free_axis_menu_rank_histograms": {
            field: dict(sorted(values.items())) for field, values in rank_histograms.items()
        },
        "choice_rank_tuple_histogram": dict(sorted(choice_rank_tuples.items())),
        "unique_choice_rank_tuples": len(choice_rank_tuples),
        "locked_axis_histograms": {
            field: dict(sorted(values.items())) for field, values in locked_histograms.items()
        },
        "selection_file": str(selection_path.resolve()),
        "selection_file_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "ordered_task_ids_sha256": ordered_ids_sha256,
    }
    _write_json(output / "freedom_contract_summary.json", summary)
    return summary


def solver_cohort(args: Any) -> list[dict[str, Any]]:
    """Load and freeze the ordered V3 Solver cohort used to derive sample seeds."""

    from .pipeline import _check_protocol, _read_jsonl

    output = Path(args.output_dir)
    verified = _read_jsonl(output / "verified_tasks.jsonl")
    requested = _read_jsonl(output / "solver_eligible_v3.jsonl")
    requested_ids = [str(record.get("task_id", "")) for record in requested if record.get("task_id")]
    if len(requested_ids) != len(set(requested_ids)):
        raise ValueError("V3 Solver selection contains duplicate task IDs")
    verified_by_id = {str(record["task_id"]): record for record in verified}
    missing = set(requested_ids) - set(verified_by_id)
    if missing:
        raise ValueError(f"V3 Solver selection contains {len(missing)} unknown task IDs")
    selected = [verified_by_id[task_id] for task_id in requested_ids]
    if not selected:
        raise ValueError("V3 Solver selection is empty")
    ordered_ids = "\n".join(requested_ids).encode()
    selection_path = output / "solver_eligible_v3.jsonl"
    _check_protocol(output, "score_selection", {
        "version": 1,
        "proposal_mode": "dynamath_constrained_choice_v3",
        "selection_file": str(selection_path.resolve()),
        "selection_file_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "selected": len(selected),
        "ordered_task_ids_sha256": hashlib.sha256(ordered_ids).hexdigest(),
    }, "difficulty.jsonl")
    return selected


def export_capacity(args: Any, selected: list[dict[str, Any]] | None = None) -> dict[str, int]:
    """Count strict frontier capacity and apply family caps."""

    from .pipeline import _record_map

    selected = selected or solver_cohort(args)
    scores = _record_map(Path(args.output_dir) / "difficulty.jsonl", "task_id")
    per_family: Counter[str] = Counter()
    score_errors = hard = easy = 0
    for item in selected:
        score = scores.get(str(item["task_id"]))
        if not score or score.get("status") != "ok":
            score_errors += 1
            continue
        successes = int(score.get("successes", -1))
        if args.frontier_min <= successes <= args.frontier_max:
            per_family[str(item["family_id"])] += 1
        elif successes < args.frontier_min:
            hard += 1
        else:
            easy += 1
    frontier = sum(per_family.values())
    return {
        "frontier_before_cap": frontier,
        "capacity_after_family_cap": sum(
            min(count, args.max_per_family) for count in per_family.values()
        ),
        "families": len(per_family),
        "hard": hard,
        "easy": easy,
        "score_errors": score_errors,
        "quality_rejected": 0,
    }


def validate_candidate(raw: dict[str, Any], args: Any) -> dict[str, Any]:
    """Execute one DSL program and return a solver-ready task bundle."""

    index = int(str(raw["candidate_id"]).rsplit("_", 1)[-1])
    seeds = [args.seed + index * 10_000]
    seeds.extend(920_000 + offset for offset in range(args.dynamath_validation_seeds - 1))
    execution = run_dynamath_program(
        raw["code"],
        seeds,
        DynaMathSandboxConfig(
            mode=args.sandbox,
            timeout_seconds=args.sandbox_timeout,
            cpu_seconds=args.sandbox_cpu_seconds,
            memory_mb=args.sandbox_memory_mb,
            validation_seeds=args.dynamath_validation_seeds,
            demo_count=args.dynamath_demo_count,
        ),
    )
    spec = execution["spec"]
    condition = int(raw["plan_id"]) // _plans_per_group(args)
    envelope = design_envelope(condition, int(args.seed) + condition)
    envelope_error = plan_contract_error(raw.get("plan", {}), envelope)
    envelope_error = envelope_error or contract_error(spec, envelope)
    if envelope_error is not None:
        raise DynaMathProgramError(envelope_error, "contract")
    task = execution["task"]
    family = rule_family(spec)
    semantic = semantic_family(spec)
    task_hash = execution["task_hash"]
    validation = execution["validation"]
    return {
        "task_type": "dynamath",
        "candidate_id": raw["candidate_id"],
        "task_id": f"qwen_dynamath_{task_hash[:16]}",
        "family_id": "dynamath_" + digest(semantic)[:20],
        "parent_task_ids": raw.get("parent_task_ids", []),
        "plan_id": raw["plan_id"],
        "variant": raw["variant"],
        "description": raw.get("description") or raw.get("plan", {}).get("description", ""),
        "plan": raw.get("plan", {}),
        "code": raw["code"],
        "program_hash": _source_hash(raw["code"]),
        "structural_hash": structural_hash(raw["code"]),
        "behavior_hash": digest(execution["validation_specs"]),
        "task_hash": task_hash,
        "task_fingerprint": digest(semantic),
        "spec": spec,
        "choice_ranks": choice_ranks(spec, envelope),
        "task": task,
        "hidden_validation": {
            "seeds": seeds,
            "specs": execution["validation_specs"],
            "bundles": validation,
            "style_counterfactual": execution["style_counterfactual"],
            "demo_count": args.dynamath_demo_count,
        },
        "generator": {
            "name": "trusted_dynamath_renderer_v1",
            "source_sha256": validator_digest(),
        },
        "sandbox_isolation": execution["isolation"],
        "normalizations": execution["normalizations"],
        "generation": raw.get("generation", {}),
        "family": family,
    }


def verify(args: Any) -> dict[str, Any]:
    from .pipeline import _append_jsonl, _check_protocol, _jsonable, _read_jsonl, _record_map

    output = args.output_dir
    protocol = {
        key: _jsonable(getattr(args, key))
        for key in (
            "seed",
            "sandbox",
            "sandbox_timeout",
            "sandbox_cpu_seconds",
            "sandbox_memory_mb",
            "dynamath_demo_count",
            "dynamath_validation_seeds",
        )
    }
    protocol.update(
        validator_sha256=validator_digest(),
        answer_type="integer",
        plans_per_group=_plans_per_group(args),
    )
    _check_protocol(output, "validation", protocol, "verified_tasks.jsonl")
    candidates = _record_map(output / "raw_candidates.jsonl", "candidate_id")
    candidates.update(_record_map(output / "repair_candidates.jsonl", "candidate_id"))
    raw = [record for record in candidates.values() if record.get("status") == "ok"]
    verified_path = output / "verified_tasks.jsonl"
    rejected_path = output / "rejected_candidates.jsonl"
    completed = set(_record_map(verified_path, "candidate_id")) | set(
        _record_map(rejected_path, "candidate_id")
    )
    existing = _read_jsonl(verified_path)
    memory = TaskMemory(args.memory_file)
    known = existing + memory.previous(args.run_id)
    seen = {key: {item[key] for item in known if key in item} for key in DEDUP_KEYS}
    pending = [record for record in raw if record["candidate_id"] not in completed]

    def one(record: dict[str, Any]) -> tuple[dict[str, Any], str | None, str | None]:
        try:
            return validate_candidate(record, args), None, None
        except UnsafeCode as exc:
            return record, f"{type(exc).__name__}: {exc}", "static"
        except DynaMathProgramError as exc:
            return record, f"{type(exc).__name__}: {exc}", exc.validation_stage
        except Exception as exc:
            return record, f"{type(exc).__name__}: {exc}", "infrastructure"

    accepted_new = rejected_new = 0
    with ThreadPoolExecutor(max_workers=args.verify_workers) as pool:
        futures = {pool.submit(one, record): record for record in pending}
        for future in as_completed(futures):
            record = futures[future]
            try:
                candidate, error, validation_stage = future.result()
            except Exception as exc:
                candidate = record
                error = f"{type(exc).__name__}: {exc}"
                validation_stage = "infrastructure"
            if error is None:
                duplicate = next((key for key in DEDUP_KEYS if candidate[key] in seen[key]), None)
                if duplicate is None:
                    for key in DEDUP_KEYS:
                        seen[key].add(candidate[key])
                    _append_jsonl(verified_path, [candidate])
                    accepted_new += 1
                else:
                    error = f"duplicate_{duplicate}"
                    validation_stage = "duplicate"
            if error is not None:
                rejection = {
                    "candidate_id": record["candidate_id"],
                    "stage": "verify",
                    "validation_stage": validation_stage,
                    "error": error,
                }
                # A duplicate is still a valid, audited DynaMath program.  Keep
                # its semantic choices so proposer reward shaping can penalize
                # the collision while crediting alternative menu ranks.
                if validation_stage == "duplicate" and candidate.get("choice_ranks") is not None:
                    rejection["choice_ranks"] = candidate["choice_ranks"]
                _append_jsonl(
                    rejected_path,
                    [rejection],
                )
                rejected_new += 1
            processed = accepted_new + rejected_new
            if processed and (processed % 100 == 0 or processed == len(pending)):
                print(
                    f"[verify:dynamath] processed {processed}/{len(pending)}, accepted {accepted_new}",
                    flush=True,
                )
    memory.update(_read_jsonl(verified_path), {}, args.run_id, args.model_path, compact=True)
    freedom = audit_freedom_contract(args)
    return {
        "eligible_raw": len(raw),
        "verified_total": len(_read_jsonl(verified_path)),
        "accepted_new": accepted_new,
        "rejected_new": rejected_new,
        "v3_contract_eligible": freedom["eligible"],
        "v3_contract_rejected": freedom["rejected"],
        "effective_freedom": freedom["effective_freedom"],
        "effective_freedom_target_met": freedom["effective_freedom_target_met"],
    }
