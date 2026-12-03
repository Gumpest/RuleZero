"""Prompts, exact answer parsing, and VERL export for dynamic visual math."""

from __future__ import annotations

import base64
import re
from types import SimpleNamespace
from typing import Any


BOXED_INTEGER = re.compile(r"(?<!\\)\\boxed\s*\{\s*([+-]?\d+)\s*\}")


def parse_answer(text: str) -> str | None:
    matches = BOXED_INTEGER.findall(text[-4000:])
    if not matches:
        return None
    return str(int(matches[-1]))


def solver_exact(response: str, expected: str) -> tuple[bool, str | None, str | None]:
    try:
        clean_expected = str(int(expected))
    except (TypeError, ValueError) as exc:
        raise ValueError("DynaMath ground truth must be an integer") from exc
    parsed = parse_answer(response)
    if parsed is None:
        return False, None, "no valid boxed integer found"
    return parsed == clean_expected, parsed, None


def build_prompt(task: dict[str, Any]) -> str:
    parts = [
        "You are solving a dynamic visual mathematics rule-transfer task.",
        "Infer one hidden numerical rule from the demonstrations. The same rule maps the visual information in every image to its answer.",
        "Apply that rule to the query. Do not assume the conventional quantity normally requested by this kind of diagram; the demonstrations define the task.",
    ]
    for index, demo in enumerate(task["demos"], 1):
        parts.extend((
            "",
            f"Demonstration {index}:",
            str(demo["question"]),
            "<image>",
            f"Demonstration {index} answer: {demo['answer']}",
        ))
    parts.extend((
        "",
        "Query:",
        str(task["query"]["question"]),
        "<image>",
        "Return only the final integer in the exact form \\boxed{42}. Do not include explanations or other text.",
    ))
    return "\n".join(parts)


def _images(task: dict[str, Any]) -> list[dict[str, bytes]]:
    instances = list(task["demos"]) + [task["query"]]
    return [
        {"bytes": base64.b64decode(item["image_png"], validate=True)}
        for item in instances
    ]


def solver_messages(task: dict[str, Any]) -> list[dict[str, Any]]:
    from verl.utils.dataset.rl_dataset import RLHFDataset

    row = {
        "prompt": [{"role": "user", "content": build_prompt(task)}],
        "images": _images(task),
    }
    builder = SimpleNamespace(image_key="images", video_key="videos", audio_key="audios", processor=True)
    return RLHFDataset._build_messages(builder, row, "prompt")


def make_verl_record(item: dict[str, Any], index: int, split: str = "train") -> dict[str, Any]:
    task = item["task"]
    difficulty = item.get("difficulty", {})
    source_step = difficulty.get("trajectory_source_step")
    return {
        "data_source": "qwen35_online_dynamath",
        "prompt": [{"role": "user", "content": build_prompt(task)}],
        "images": _images(task),
        "ability": "dynamic_visual_math_reasoning",
        "reward_model": {"style": "rule", "ground_truth": str(task["query"]["answer"])},
        "extra_info": {
            "index": index,
            "split": split,
            "task_id": item["task_id"],
            "family_id": item["family_id"],
            "task_hash": item["task_hash"],
            "solver_successes": int(difficulty.get("successes", -1)),
            "solver_samples": int(difficulty.get("samples", -1)),
            "rollout_cache_path": difficulty.get("trajectory_file", ""),
            "rollout_cache_sha256": difficulty.get("trajectory_sha256", ""),
            "rollout_source_step": int(source_step) if source_step is not None else -1,
        },
    }


def reward_score(solution_str: str, ground_truth: str) -> dict[str, Any]:
    exact, parsed, _ = solver_exact(solution_str, ground_truth)
    format_reward = float(parsed is not None)
    accuracy_reward = float(exact)
    return {
        "score": 0.1 * format_reward + 0.9 * accuracy_reward,
        "format_reward": format_reward,
        "shape_reward": 0.0,
        "cell_reward": 0.0,
        "accuracy_reward": accuracy_reward,
        "used_boxed_answer": parsed is not None,
        "pred": parsed or "",
    }
