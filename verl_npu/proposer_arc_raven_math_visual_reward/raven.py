"""I-RAVEN-Mesh prompt construction, answer parsing, and VERL export."""

from __future__ import annotations

import base64
import re
from types import SimpleNamespace
from typing import Any

CHOICES = "ABCDEFGH"
BOXED_CHOICE = re.compile(r"(?<!\\)\\boxed\s*\{\s*([A-Ha-h1-8])\s*\}")


def answer_letter(index: int) -> str:
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < 8:
        raise ValueError("RAVEN answer index must be in 0..7")
    return CHOICES[index]


def parse_choice(text: str) -> str | None:
    matches = BOXED_CHOICE.findall(text[-4000:])
    if not matches:
        return None
    value = matches[-1].upper()
    return CHOICES[int(value) - 1] if value.isdigit() else value


def solver_exact(response: str, expected: int) -> tuple[bool, str | None, str | None]:
    parsed = parse_choice(response)
    if parsed is None:
        return False, None, "no valid boxed choice A-H found"
    return parsed == answer_letter(expected), parsed, None


def build_prompt(task: dict[str, Any]) -> str:
    configuration = task.get("configuration", "unknown")
    return f"""You are solving an I-RAVEN-Mesh visual matrix problem.
The first image is a 3x3 matrix read left-to-right and top-to-bottom; its bottom-right panel is missing.
The second image contains exactly eight answer choices labeled A through H.
Infer every row rule, including the overlaid Mesh line pattern, and select the unique panel that completes the matrix.
Configuration family: {configuration}.
Return only the chosen letter in the exact form \\boxed{{A}}. Do not include explanations or other text.

Matrix:
<image>

Answer choices A-H:
<image>

Answer format: \\boxed{{A}}"""


def _images(task: dict[str, Any]) -> list[dict[str, bytes]]:
    return [
        {"bytes": base64.b64decode(task["context_png"], validate=True)},
        {"bytes": base64.b64decode(task["choices_png"], validate=True)},
    ]


def solver_messages(task: dict[str, Any]) -> list[dict[str, Any]]:
    from verl.utils.dataset.rl_dataset import RLHFDataset

    row = {"prompt": [{"role": "user", "content": build_prompt(task)}], "images": _images(task)}
    builder = SimpleNamespace(image_key="images", video_key="videos", audio_key="audios", processor=True)
    return RLHFDataset._build_messages(builder, row, "prompt")


def make_verl_record(item: dict[str, Any], index: int, split: str = "train") -> dict[str, Any]:
    task = item["task"]
    difficulty = item.get("difficulty", {})
    source_step = difficulty.get("trajectory_source_step")
    return {
        "data_source": "qwen35_online_iraven_mesh",
        "prompt": [{"role": "user", "content": build_prompt(task)}],
        "images": _images(task),
        "ability": "abstract_visual_reasoning",
        "reward_model": {"style": "rule", "ground_truth": answer_letter(task["target"])},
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
    expected = ground_truth.strip().upper()
    if expected not in CHOICES:
        raise ValueError("invalid I-RAVEN-Mesh ground truth")
    parsed = parse_choice(solution_str)
    format_reward = float(parsed is not None)
    accuracy_reward = float(parsed == expected)
    return {
        "score": 0.1 * format_reward + 0.9 * accuracy_reward,
        "format_reward": format_reward,
        "shape_reward": 0.0,
        "cell_reward": 0.0,
        "accuracy_reward": accuracy_reward,
        "used_boxed_answer": parsed is not None,
        "pred": parsed or "",
    }
