"""Dynamic validation, task materialization, and content hashing."""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .arc import compact_json, normalize_grid
from .sandbox import SandboxConfig, run_program
from .memory import digest, family_id, structural_hash, task_fingerprint


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def program_hash(code: str) -> str:
    try:
        normalized = ast.dump(ast.parse(code), annotate_fields=True, include_attributes=False)
    except SyntaxError:
        normalized = code.strip()
    return sha256_text(normalized)


def canonical_task(task: dict[str, Any]) -> str:
    clean = {
        "train": [
            {"input": normalize_grid(pair["input"]), "output": normalize_grid(pair["output"])}
            for pair in task["train"]
        ],
        "test": [
            {
                "input": normalize_grid(pair["input"]),
                **({"output": normalize_grid(pair["output"])} if "output" in pair else {}),
            }
            for pair in task["test"]
        ],
    }
    return json.dumps(clean, sort_keys=True, separators=(",", ":"))


def task_hash(task: dict[str, Any]) -> str:
    return sha256_text(canonical_task(task))


@dataclass(frozen=True)
class ValidationConfig:
    train_pairs: int = 3
    test_pairs: int = 1
    hidden_pairs: int = 4
    max_dim: int = 30
    min_changed_pairs: int = 6
    min_unique_inputs: int = 6
    min_unique_outputs: int = 2
    require_nonzero_output: bool = True
    min_color_equivariance: float = 0.0

    @property
    def total_pairs(self) -> int:
        return self.train_pairs + self.test_pairs + self.hidden_pairs


def _grid_hash(grid: Any) -> str:
    return sha256_text(compact_json(normalize_grid(grid)))


def visible_quality_error(task: dict[str, Any]) -> str | None:
    """Return the first low-value visible-task failure, if any."""
    test = task["test"][0]
    if test["input"] == test["output"]:
        return "test input equals test output"

    outputs = [pair["output"] for pair in task["train"] + task["test"]]
    if all(len({cell for row in output for cell in row}) == 1 for output in outputs):
        return "all visible outputs are single-color grids"

    unique_outputs = len({_grid_hash(output) for output in outputs})
    required = min(3, len(outputs))
    if unique_outputs < required:
        return f"insufficient visible output diversity: {unique_outputs} unique, need {required}"
    return None


def validate_candidate(
    raw: dict[str, Any],
    sandbox: SandboxConfig,
    validation: ValidationConfig,
    seed: int,
) -> dict[str, Any]:
    """Execute a candidate on train/test/hidden seeds and build one ARC task."""
    candidate_index = int(str(raw["candidate_id"]).rsplit("_", 1)[-1])
    seeds = [seed + candidate_index * 10_000 + offset for offset in range(validation.total_pairs)]
    execution = run_program(raw["code"], seeds, sandbox, max_dim=validation.max_dim)
    examples = execution["examples"]
    if len(examples) != validation.total_pairs:
        raise ValueError("sandbox returned the wrong number of examples")

    input_hashes = {_grid_hash(example["input"]) for example in examples}
    output_hashes = {_grid_hash(example["output"]) for example in examples}
    changed = sum(example["input"] != example["output"] for example in examples)
    nonzero_outputs = sum(any(cell != 0 for row in example["output"] for cell in row) for example in examples)
    if len(input_hashes) < min(validation.min_unique_inputs, validation.total_pairs):
        raise ValueError(f"insufficient input diversity: {len(input_hashes)} unique")
    if len(output_hashes) < validation.min_unique_outputs:
        raise ValueError(f"insufficient output diversity: {len(output_hashes)} unique")
    if changed < min(validation.min_changed_pairs, validation.total_pairs):
        raise ValueError(f"too many identity examples: only {changed} changed")
    if validation.require_nonzero_output and nonzero_outputs != validation.total_pairs:
        raise ValueError("at least one generated output is all background")
    equivariance = execution["color_equivariance"]
    equivariance_rate = equivariance["passes"] / max(equivariance["trials"], 1)
    if equivariance_rate < validation.min_color_equivariance:
        raise ValueError(f"color-equivariance rate {equivariance_rate:.3f} is below threshold")

    visible = examples[: validation.train_pairs + validation.test_pairs]
    task = {
        "train": [
            {"input": example["input"], "output": example["output"]}
            for example in visible[: validation.train_pairs]
        ],
        "test": [
            {"input": example["input"], "output": example["output"]}
            for example in visible[validation.train_pairs :]
        ],
    }
    if error := visible_quality_error(task):
        raise ValueError(error)
    p_hash = program_hash(raw["code"])
    t_hash = task_hash(task)
    # A fixed probe set catches equivalent implementations across different
    # round seeds. Run in a fresh worker so probe results do not depend on history.
    probes = run_program(raw["code"], list(range(910_000, 910_008)), sandbox, max_dim=validation.max_dim)
    behavior_hash = digest([{"input": p["input"], "output": p["output"]} for p in probes["examples"]])
    return {
        "candidate_id": raw["candidate_id"],
        "task_id": f"qwen_arc_{t_hash[:16]}",
        "family_id": family_id(raw.get("plan", {})),
        "parent_task_ids": raw.get("parent_task_ids", []),
        "plan_id": raw["plan_id"],
        "variant": raw["variant"],
        "description": raw.get("description") or raw.get("plan", {}).get("description", ""),
        "plan": raw.get("plan", {}),
        "code": raw["code"],
        "program_hash": p_hash,
        "structural_hash": structural_hash(raw["code"]),
        "behavior_hash": behavior_hash,
        "task_hash": t_hash,
        "task_fingerprint": task_fingerprint(task),
        "task": task,
        "hidden_validation": {
            "pairs": validation.hidden_pairs,
            "seeds": seeds,
            "changed_pairs": changed,
            "unique_inputs": len(input_hashes),
            "unique_outputs": len(output_hashes),
            "color_equivariance": equivariance,
        },
        "sandbox_isolation": execution["isolation"],
        "generation": raw.get("generation", {}),
    }
