"""Small, auditable task memory shared by serial evolution rounds."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def family_id(plan: dict) -> str:
    # Content-derived identity, independent of round-local plan numbers.
    rule = re.sub(r"\W+", " ", plan.get("description", "").lower()).strip()
    return "rule_" + digest(rule)[:20]


def structural_hash(code: str) -> str:
    """Ignore comments/docstrings; normalize arguments of simple functions."""
    tree = ast.parse(code)
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef):
            continue
        if function.body and isinstance(function.body[0], ast.Expr):
            value = function.body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                function.body.pop(0)
        # Fall back to the literal AST when nested scopes make renaming ambiguous.
        if any(isinstance(n, (ast.FunctionDef, ast.Lambda, ast.ClassDef)) for stmt in function.body for n in ast.walk(stmt)):
            continue
        arguments = function.args.posonlyargs + function.args.args + function.args.kwonlyargs
        # Internal helpers can be called by keyword; preserve their argument names.
        if function.name not in {"main", "generate_input"}:
            continue
        mapping = {arg.arg: f"__arc_arg_{i}" for i, arg in enumerate(arguments)}
        if any(isinstance(n, ast.Name) and n.id.startswith("__arc_arg_") for n in ast.walk(function)):
            continue
        for arg in arguments:
            arg.arg = mapping[arg.arg]
        for stmt in function.body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and node.id in mapping:
                    node.id = mapping[node.id]
    return digest(ast.dump(tree, include_attributes=False))


def task_fingerprint(task: dict) -> str:
    """Detect whole-task rotations/reflections and consistent color renamings.

    This is an instance fingerprint, not a proof that two programs are equivalent.
    The same transformation is applied to every input and output.
    """
    variants = []
    for mirrored in (False, True):
        for turns in range(4):
            colors: dict[int, int] = {}
            candidate = copy.deepcopy(task)
            for split in ("train", "test"):
                for pair in candidate[split]:
                    for key in ("input", "output"):
                        grid = pair[key]
                        if mirrored:
                            grid = [row[::-1] for row in grid]
                        for _ in range(turns):
                            grid = [list(row) for row in zip(*grid[::-1])]
                        pair[key] = [[colors.setdefault(cell, len(colors)) for cell in row] for row in grid]
            variants.append(digest(candidate))
    return min(variants)


class TaskMemory:
    """One atomic JSON snapshot; callers serialize writers with the run lock."""

    def __init__(self, path: Path | None):
        self.path = path
        self.records = json.loads(path.read_text())["tasks"] if path and path.exists() else {}

    def previous(self, run_id: str) -> list[dict]:
        return [record for record in self.records.values() if record["run_id"] != run_id]

    def context(self, run_id: str, seed: int, limit: int = 3) -> list[dict]:
        records = [r for r in self.previous(run_id) if r.get("difficulty", {}).get("status") == "ok"]
        rng = random.Random(seed)
        rng.shuffle(records)
        records.sort(key=lambda r: abs(r["difficulty"]["success_rate"] - 0.5))
        selected, families = [], set()
        for record in records:
            if record["family_id"] in families:
                continue
            selected.append({
                "task_id": record["task_id"],
                "description": record["description"][:600],
                "success_rate_at_generation": record["difficulty"]["success_rate"],
                "model_path": record.get("model_path", ""),
            })
            families.add(record["family_id"])
            if len(selected) == limit:
                break
        return selected

    def update(
        self,
        items: list[dict],
        scores: dict,
        run_id: str,
        model_path: str,
        *,
        compact: bool = False,
    ) -> None:
        if self.path is None:
            return
        for item in items:
            task_id = item["task_id"]
            if compact:
                keep = {
                    "task_type", "task_id", "family_id", "description", "parent_task_ids",
                    "program_hash", "structural_hash", "behavior_hash", "task_hash",
                    "task_fingerprint", "generator",
                }
                record = {key: value for key, value in item.items() if key in keep}
            else:
                record = dict(item)
            record.update(run_id=run_id, model_path=model_path)
            if task_id in scores:
                record["difficulty"] = {k: v for k, v in scores[task_id].items() if k != "attempts"}
            elif task_id in self.records and "difficulty" in self.records[task_id]:
                record["difficulty"] = self.records[task_id]["difficulty"]
            self.records[task_id] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"version": 1, "tasks": self.records}, ensure_ascii=False))
        temporary.replace(self.path)
