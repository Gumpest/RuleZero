# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Custom reward dispatcher for ARC, I-RAVEN-Mesh, and MathVista validation.

The model is expected to emit:
    \boxed{[["A","."],[".","B"]]}
"""

from __future__ import annotations

import json
import re
from typing import Any

VALID_SYMBOLS = {".", "A", "B", "C", "D", "E", "F", "G", "H", "I"}
BOXED_PREFIX_PATTERN = re.compile(r"(?<!\\)\\boxed\s*\{")
GRID_PATTERN = re.compile(r"\[\s*\[.*\]\s*\]", re.DOTALL)
SOLUTION_CLIP_CHARS = 4000


def _clip_solution(solution_str: str) -> str:
    if len(solution_str) > SOLUTION_CLIP_CHARS:
        return solution_str[-SOLUTION_CLIP_CHARS:]
    return solution_str


def _normalize_cell(cell: Any) -> str | None:
    if isinstance(cell, str):
        value = cell.strip()
        if value in VALID_SYMBOLS:
            return value
    return None


def _is_rectangular(grid: list[list[str]]) -> bool:
    if not grid:
        return False
    width = len(grid[0])
    if width == 0:
        return False
    return all(len(row) == width for row in grid)


def _validate_grid(raw_grid: Any) -> list[list[str]] | None:
    if not isinstance(raw_grid, list) or not raw_grid:
        return None

    normalized_grid: list[list[str]] = []
    for row in raw_grid:
        if not isinstance(row, list) or not row:
            return None
        normalized_row: list[str] = []
        for cell in row:
            normalized_cell = _normalize_cell(cell)
            if normalized_cell is None:
                return None
            normalized_row.append(normalized_cell)
        normalized_grid.append(normalized_row)

    if not _is_rectangular(normalized_grid):
        return None
    return normalized_grid


def _parse_json_grid(candidate: str) -> list[list[str]] | None:
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return _validate_grid(parsed)


def _iter_boxed_contents(solution_str: str):
    for match in BOXED_PREFIX_PATTERN.finditer(solution_str):
        start = match.end()
        depth = 1
        idx = start
        while idx < len(solution_str):
            char = solution_str[idx]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    yield solution_str[start:idx].strip()
                    break
            idx += 1


def _extract_predicted_grid(solution_str: str) -> tuple[list[list[str]] | None, bool]:
    solution_str = _clip_solution(solution_str)

    boxed_candidates = list(_iter_boxed_contents(solution_str))
    for candidate in reversed(boxed_candidates):
        boxed_grid = _parse_json_grid(candidate)
        if boxed_grid is not None:
            return boxed_grid, True

    grid_matches = GRID_PATTERN.findall(solution_str)
    for candidate in reversed(grid_matches):
        fallback_grid = _parse_json_grid(candidate)
        if fallback_grid is not None:
            return fallback_grid, False

    return None, False


def _compute_cell_accuracy(pred_grid: list[list[str]], target_grid: list[list[str]]) -> float:
    if len(pred_grid) != len(target_grid) or len(pred_grid[0]) != len(target_grid[0]):
        return 0.0

    total = len(target_grid) * len(target_grid[0])
    correct = 0
    for pred_row, target_row in zip(pred_grid, target_grid, strict=False):
        for pred_cell, target_cell in zip(pred_row, target_row, strict=False):
            if pred_cell == target_cell:
                correct += 1
    return correct / total


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    format_weight: float = 0.05,
    shape_weight: float = 0.10,
    cell_weight: float = 0.25,
    exact_weight: float = 0.60,
):
    if data_source == "qwen35_online_iraven_mesh":
        from proposer_arc_raven_math_visual_reward.raven import reward_score

        return reward_score(solution_str, ground_truth)
    if data_source == "qwen35_online_dynamath":
        from proposer_arc_raven_math_visual_reward.dynamath import reward_score

        return reward_score(solution_str, ground_truth)
    if data_source == "mathvista_testmini_local":
        from proposer_arc_raven_math_visual_reward.mathvista import reward_score

        return reward_score(solution_str, ground_truth)
    del extra_info

    target_grid = _parse_json_grid(ground_truth)
    if target_grid is None:
        raise ValueError("Invalid ARC ground truth: expected a JSON list of symbol rows.")

    pred_grid, used_boxed_answer = _extract_predicted_grid(solution_str)
    if pred_grid is None:
        return {
            "score": 0.0,
            "format_reward": 0.0,
            "shape_reward": 0.0,
            "cell_reward": 0.0,
            "accuracy_reward": 0.0,
            "used_boxed_answer": False,
            "pred": "",
        }

    format_reward = 1.0 if used_boxed_answer else 0.5
    same_shape = len(pred_grid) == len(target_grid) and len(pred_grid[0]) == len(target_grid[0])
    shape_reward = 1.0 if same_shape else 0.0
    cell_reward = _compute_cell_accuracy(pred_grid, target_grid) if same_shape else 0.0
    accuracy_reward = 1.0 if pred_grid == target_grid else 0.0

    score = (
        format_weight * format_reward
        + shape_weight * shape_reward
        + cell_weight * cell_reward
        + exact_weight * accuracy_reward
    )

    return {
        "score": score,
        "format_reward": format_reward,
        "shape_reward": shape_reward,
        "cell_reward": cell_reward,
        "accuracy_reward": accuracy_reward,
        "used_boxed_answer": used_boxed_answer,
        "pred": json.dumps(pred_grid, separators=(",", ":")),
    }
