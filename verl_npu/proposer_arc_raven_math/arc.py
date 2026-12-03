"""ARC grid validation, text rendering, answer parsing, and VERL export."""

from __future__ import annotations

import base64
import json
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import Any

SYMBOLS = (".", "A", "B", "C", "D", "E", "F", "G", "H", "I")
SYMBOL_TO_INT = {symbol: value for value, symbol in enumerate(SYMBOLS)}

Grid = list[list[int]]


@lru_cache(maxsize=1)
def _arc_agi_preprocessor() -> ModuleType:
    return _load_module("examples/data_preprocess/arc_agi.py")


@lru_cache(maxsize=2)
def _load_module(relative_path: str) -> ModuleType:
    path = Path(__file__).parents[1] / relative_path
    spec = spec_from_file_location(f"arc_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load ARC preprocessor: {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_grid(value: Any, max_dim: int = 30) -> Grid:
    """Return a JSON-native ARC grid or raise ValueError."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list) or not value or len(value) > max_dim:
        raise ValueError("grid must contain 1..max_dim rows")
    width = len(value[0]) if isinstance(value[0], list) else 0
    if width < 1 or width > max_dim:
        raise ValueError("grid must contain 1..max_dim columns")
    result: Grid = []
    for row in value:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("grid must be rectangular")
        clean_row: list[int] = []
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise ValueError("ARC cells must be integer colors 0..9")
            clean_row.append(cell)
        result.append(clean_row)
    return result


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def grid_to_symbols(grid: Any) -> list[list[str]]:
    return [[SYMBOLS[cell] for cell in row] for row in normalize_grid(grid)]


def symbol_grid_json(grid: Any) -> str:
    return compact_json(grid_to_symbols(grid))


def render_grid(grid: Any) -> str:
    clean = normalize_grid(grid)
    return f"{len(clean)}x{len(clean[0])}\n{symbol_grid_json(clean)}"


def _json_arrays(text: str, start_at: int = 0):
    decoder = json.JSONDecoder()
    for start in range(start_at, len(text)):
        if not text.startswith("[[", start):
            continue
        try:
            value, _ = decoder.raw_decode(text[start:])
            yield value
        except json.JSONDecodeError:
            continue


def parse_symbol_grid(text: str, max_dim: int = 30) -> Grid:
    r"""Parse the last valid symbolic grid, preferring content after \boxed."""
    boxed = text.rfind("\\boxed")
    groups = [list(_json_arrays(text, boxed))] if boxed >= 0 else []
    groups.append(list(_json_arrays(text)))
    for candidates in groups:
        for value in reversed(candidates):
            if not isinstance(value, list):
                continue
            try:
                numeric = [[SYMBOL_TO_INT[cell] for cell in row] for row in value]
                return normalize_grid(numeric, max_dim=max_dim)
            except (KeyError, TypeError, ValueError):
                continue
    raise ValueError("no valid symbolic ARC grid found")


def multimodal_messages(prompt: str, images: list[dict], image_patch_size: int = 16) -> list[dict[str, Any]]:
    """Prepare one stored ARC row for local processor length measurement."""
    from PIL import Image
    from qwen_vl_utils.vision_process import fetch_image

    text_parts = prompt.split("<image>")
    if len(text_parts) != len(images) + 1:
        raise ValueError("ARC prompt/image count mismatch")
    content = []
    for index, text in enumerate(text_parts):
        if index:
            # RLHFDataset.process_vision_info runs this before the HF processor.
            # Preserve that intermediate image losslessly for vLLM's processor.
            source = Image.open(BytesIO(images[index - 1]["bytes"]))
            prepared = fetch_image({"image": source}, image_patch_size=image_patch_size)
            buffer = BytesIO()
            prepared.save(buffer, format="PNG")
            png = base64.b64encode(buffer.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}})
        content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def solver_exact(response: str, expected: Any) -> tuple[bool, Grid | None, str | None]:
    # Use the actual training reward parser, including its answer clipping rules.
    reward = _load_module("examples/reward_function/arc_symbol_reward.py")
    result = reward.compute_score("arc", response, symbol_grid_json(expected))
    if not result["pred"]:
        return False, None, "training reward parser found no valid grid"
    parsed = [[SYMBOL_TO_INT[cell] for cell in row] for row in json.loads(result["pred"])]
    return bool(result["accuracy_reward"]), parsed, None


def make_verl_record(item: dict[str, Any], index: int, split: str = "train") -> dict[str, Any]:
    """Convert an accepted task to the multimodal ARC schema consumed by VERL."""
    preprocessor = _arc_agi_preprocessor()
    task = item["task"]
    expected = task["test"][0]["output"]
    difficulty = item.get("difficulty", {})
    rollout_source_step = difficulty.get("trajectory_source_step")
    return {
        "data_source": "qwen35_online_arc",
        "prompt": [{"role": "user", "content": preprocessor.build_prompt(task)}],
        "images": preprocessor.build_images(task),
        "ability": "arc_text_reasoning",
        "reward_model": {
            "style": "rule",
            "ground_truth": symbol_grid_json(expected),
        },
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
            "rollout_source_step": int(rollout_source_step) if rollout_source_step is not None else -1,
        },
    }
