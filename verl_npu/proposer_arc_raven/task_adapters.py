"""Minimal task dispatch shared by the ARC and I-RAVEN-Mesh pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

TASK_ARC = "arc"
TASK_RAVEN = "iraven_mesh"
TASKS = {TASK_ARC, TASK_RAVEN}


def task_type(args: Any) -> str:
    value = getattr(args, "task_type", TASK_ARC)
    if value not in TASKS:
        raise ValueError(f"unsupported task type: {value}")
    return value


def prompt_provider(args: Any):
    if task_type(args) == TASK_RAVEN:
        from .raven_prompts import RavenPromptProvider

        return RavenPromptProvider()
    from .barc_grounding import build_prompt_provider

    return build_prompt_provider(args)


def solver_messages(args: Any, item: dict[str, Any]) -> list[dict[str, Any]]:
    if task_type(args) == TASK_RAVEN:
        from .raven import solver_messages as build
    else:
        from .verl_client import solver_messages as build
    return build(item["task"])


def solver_exact(args: Any, response: str, item: dict[str, Any]):
    if task_type(args) == TASK_RAVEN:
        from .raven import solver_exact

        return solver_exact(response, item["task"]["target"])
    from .arc import solver_exact

    return solver_exact(response, item["task"]["test"][0]["output"])


def make_record(args: Any, item: dict[str, Any], index: int, split: str):
    if task_type(args) == TASK_RAVEN:
        from .raven import make_verl_record
    else:
        from .arc import make_verl_record
    return make_verl_record(item, index, split)


def quality_error(args: Any, item: dict[str, Any]) -> str | None:
    if task_type(args) == TASK_RAVEN:
        return None
    from .verify import visible_quality_error

    return visible_quality_error(item["task"])


def protocol_sources(args: Any) -> list[Path]:
    root = Path(__file__).parents[1]
    if task_type(args) == TASK_RAVEN:
        return [
            Path(__file__).with_name("raven.py"),
            Path(__file__).with_name("raven_dsl.py"),
            Path(__file__).with_name("raven_sandbox.py"),
            Path(__file__).with_name("raven_sandbox_worker.py"),
            root / "examples/reward_function/arc_symbol_reward.py",
        ]
    return [
        Path(__file__).with_name("arc.py"),
        root / "examples/data_preprocess/arc_agi.py",
        root / "examples/reward_function/arc_symbol_reward.py",
    ]
