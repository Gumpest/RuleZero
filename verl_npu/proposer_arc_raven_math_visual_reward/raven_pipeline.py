"""Verification and materialization for policy-generated I-RAVEN-Mesh programs."""

from __future__ import annotations

import ast
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .memory import TaskMemory, digest, structural_hash
from .raven_dsl import rule_family
from .raven_sandbox import RavenProgramError, RavenSandboxConfig, run_raven_program
from .sandbox import UnsafeCode

DEDUP_KEYS = (
    "program_hash",
    "structural_hash",
    "behavior_hash",
    "task_hash",
    "task_fingerprint",
)
GENERATOR_DIGESTS = {
    "2c2630f8ed1c5427c1bda2e196db61b7756be0ec": (
        "f4f6f29ca5eb8442b625f39ac00ed1c8e33c5266af0e7695d512e1cc6929afa1"
    ),
}


def _source_hash(code: str) -> str:
    """Hash semantic Python syntax while ignoring formatting and comments."""
    try:
        value = ast.dump(ast.parse(code), annotate_fields=True, include_attributes=False)
    except SyntaxError:
        value = code.strip()
    return hashlib.sha256(value.encode()).hexdigest()


def generator_digest(root: Path) -> str:
    """Fingerprint the external renderer without importing its GPL modules."""
    source = Path(root) / "I-RAVEN"
    files = sorted(source.glob("*.py"))
    if not files:
        raise FileNotFoundError(f"I-RAVEN-Mesh generator not found: {source}")
    payload = b"".join(path.name.encode() + b"\0" + path.read_bytes() for path in files)
    return hashlib.sha256(payload).hexdigest()


def validate_generator(root: Path, commit: str) -> str:
    """Verify that the external source exactly matches its configured commit."""
    if commit not in GENERATOR_DIGESTS:
        raise ValueError(f"unsupported I-RAVEN-Mesh generator commit: {commit}")
    actual = generator_digest(root)
    if actual != GENERATOR_DIGESTS[commit]:
        raise ValueError(
            f"I-RAVEN-Mesh source does not match commit {commit}: got {actual}"
        )
    return actual


def validator_digest() -> str:
    directory = Path(__file__).parent
    names = (
        "raven_pipeline.py",
        "raven_dsl.py",
        "raven_sandbox.py",
        "raven_sandbox_worker.py",
    )
    return hashlib.sha256(b"".join((directory / name).read_bytes() for name in names)).hexdigest()


def validate_candidate(raw: dict[str, Any], args: Any) -> dict[str, Any]:
    """Execute one program and return a solver-ready, content-addressed task."""
    index = int(str(raw["candidate_id"]).rsplit("_", 1)[-1])
    # The first seed materializes this candidate. Stable probes make behavioral
    # deduplication independent of the round and candidate number.
    seeds = [args.seed + index * 10_000]
    seeds.extend(910_000 + offset for offset in range(args.raven_validation_seeds - 1))
    source_digest = getattr(args, "raven_generator_sha256", None) or validate_generator(
        args.raven_generator_root, args.raven_generator_commit
    )
    execution = run_raven_program(
        raw["code"],
        seeds,
        RavenSandboxConfig(
            generator_root=args.raven_generator_root,
            mode=args.sandbox,
            timeout_seconds=args.sandbox_timeout,
            cpu_seconds=args.sandbox_cpu_seconds,
            memory_mb=args.sandbox_memory_mb,
            validation_seeds=args.raven_validation_seeds,
        ),
    )
    spec = execution["spec"]
    probe_specs = execution["validation_specs"][1:]
    task = {
        **execution["task"],
        "configuration": spec["configuration"],
    }
    family = rule_family(spec)
    task_hash = execution["task_hash"]
    return {
        "task_type": "iraven_mesh",
        "candidate_id": raw["candidate_id"],
        "task_id": f"qwen_iraven_mesh_{task_hash[:16]}",
        "family_id": "raven_" + digest(family)[:20],
        "parent_task_ids": raw.get("parent_task_ids", []),
        "plan_id": raw["plan_id"],
        "variant": raw["variant"],
        "description": raw.get("description") or raw.get("plan", {}).get("description", ""),
        "plan": raw.get("plan", {}),
        "code": raw["code"],
        "program_hash": _source_hash(raw["code"]),
        "structural_hash": structural_hash(raw["code"]),
        "behavior_hash": digest(probe_specs or [spec]),
        "task_hash": task_hash,
        "task_fingerprint": digest({"family": family, "spec": spec}),
        "spec": spec,
        "task": task,
        "hidden_validation": {
            "seeds": seeds,
            "specs": execution["validation_specs"],
            "task_hashes": execution["validation_task_hashes"],
            "targets": execution["validation_targets"],
            "choices": 8,
        },
        "generator": {
            "commit": args.raven_generator_commit,
            "source_sha256": source_digest,
        },
        "sandbox_isolation": execution["isolation"],
        "normalizations": execution["normalizations"],
        "generation": raw.get("generation", {}),
    }


def verify(args: Any) -> dict[str, int]:
    """Validate, deduplicate, and persist RAVEN candidates."""
    # Imports stay local so the task module remains independent of ARC's CLI.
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
            "raven_generator_root",
            "raven_generator_commit",
            "raven_validation_seeds",
        )
    }
    args.raven_generator_sha256 = validate_generator(
        args.raven_generator_root, args.raven_generator_commit
    )
    protocol.update(
        validator_sha256=validator_digest(),
        generator_sha256=args.raven_generator_sha256,
        choices=8,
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
        except RavenProgramError as exc:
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
                candidate, error, validation_stage = record, f"{type(exc).__name__}: {exc}", "infrastructure"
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
                _append_jsonl(
                    rejected_path,
                    [{"candidate_id": record["candidate_id"], "stage": "verify",
                      "validation_stage": validation_stage, "error": error}],
                )
                rejected_new += 1
            processed = accepted_new + rejected_new
            if processed and (processed % 100 == 0 or processed == len(pending)):
                print(
                    f"[verify:iraven_mesh] processed {processed}/{len(pending)}, "
                    f"accepted {accepted_new}",
                    flush=True,
                )
    memory.update(_read_jsonl(verified_path), {}, args.run_id, args.model_path, compact=True)
    return {
        "eligible_raw": len(raw),
        "verified_total": len(_read_jsonl(verified_path)),
        "accepted_new": accepted_new,
        "rejected_new": rejected_new,
    }
