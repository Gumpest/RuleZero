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
Preprocess the ARC-AGI dataset into VerL parquet files.

The resulting parquet schema follows the standard VerL fields:
    - data_source
    - prompt
    - ability
    - reward_model.ground_truth
    - extra_info
"""

from __future__ import annotations

import argparse
import json
import os
import random
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw

if TYPE_CHECKING:
    import datasets


DEFAULT_ARC_TRAINING_PATH = str(Path(__file__).resolve().parents[3] / "utils/ARC-AGI/data/training")
ARC_COLORS = {
    0: "#000000",
    1: "#0074D9",
    2: "#FF4136",
    3: "#2ECC40",
    4: "#FFDC00",
    5: "#AAAAAA",
    6: "#F012BE",
    7: "#FF851B",
    8: "#7FDBFF",
    9: "#870C25",
}
INT_TO_SYM = {
    0: ".",
    1: "A",
    2: "B",
    3: "C",
    4: "D",
    5: "E",
    6: "F",
    7: "G",
    8: "H",
    9: "I",
}


def dump_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def int_grid_to_symbol_grid(grid: list[list[int]]) -> list[list[str]]:
    return [[INT_TO_SYM[int(cell)] for cell in row] for row in grid]


def format_grid(grid: list[list[int]]) -> str:
    return dump_json(int_grid_to_symbol_grid(grid))


def grid_to_png_bytes(
    grid: list[list[int]],
    cell_size: int = 24,
    gap: int = 2,
    background_color: str = "#111111",
) -> bytes:
    height = len(grid)
    width = len(grid[0]) if height else 0
    image_width = width * cell_size + (width + 1) * gap
    image_height = height * cell_size + (height + 1) * gap

    image = Image.new("RGB", (image_width, image_height), background_color)
    draw = ImageDraw.Draw(image)

    for row_idx, row in enumerate(grid):
        for col_idx, cell in enumerate(row):
            color = ARC_COLORS.get(int(cell), "#FFFFFF")
            x0 = gap + col_idx * (cell_size + gap)
            y0 = gap + row_idx * (cell_size + gap)
            x1 = x0 + cell_size - 1
            y1 = y0 + cell_size - 1
            draw.rectangle([x0, y0, x1, y1], fill=color)

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def build_images(task: dict[str, Any]) -> list[dict[str, bytes]]:
    images: list[dict[str, bytes]] = []
    for pair in task["train"]:
        images.append({"bytes": grid_to_png_bytes(pair["input"])})
        images.append({"bytes": grid_to_png_bytes(pair["output"])})
    images.append({"bytes": grid_to_png_bytes(task["test"][0]["input"])})
    return images


def get_grid_representations(grid: list[list[int]]) -> dict[str, str]:
    h = len(grid)
    w = len(grid[0]) if h else 0
    sym_grid = int_grid_to_symbol_grid(grid)

    horizontal_border = "+" + "---+" * w
    ascii_lines = [horizontal_border]
    for row in sym_grid:
        ascii_lines.append("|" + "".join(f" {cell} |" for cell in row))
        ascii_lines.append(horizontal_border)

    return {
        "dimensions": f"Dimensions: {h}x{w} ({h} rows by {w} columns)",
        "python_list": dump_json(sym_grid),
        "ascii_art": "\n".join(ascii_lines),
        "clean_text": "\n".join(" ".join(cell for cell in row) for row in sym_grid),
    }


def format_demo_block(prefix: str, pair: dict[str, list[list[int]]]) -> str:
    input_repr = get_grid_representations(pair["input"])
    output_repr = get_grid_representations(pair["output"])
    return (
        "<image>\n"
        f"{prefix} input:\n"
        f"{input_repr['dimensions']}\n"
        f"Python List: {input_repr['python_list']}\n"
        f"ASCII Grid:\n{input_repr['ascii_art']}\n"
        "<image>\n"
        f"{prefix} output:\n"
        f"{output_repr['dimensions']}\n"
        f"Python List: {output_repr['python_list']}\n"
        f"ASCII Grid:\n{output_repr['ascii_art']}\n"
    )


def build_prompt(task: dict[str, Any]) -> str:
    instruction = """
        You are solving an ARC (Abstraction and Reasoning Corpus) task.
        Infer the transformation rule from the training examples and apply it to the test input.
        For each grid, you are provided a rendered image and 3 complementary text representations.
        - Grid Dimensions
        - Python list representation
        - Boxed ASCII grid layout
        Return only the final output grid wrapped exactly in \\boxed{}.
        The content inside \\boxed{} must be a valid JSON list of lists of strings.
        Do not include explanations, reasoning, markdown, or any text outside \\boxed{}.
        Example: \\boxed{[["A","."],[".","B"]]} """

    train_blocks = []
    for idx, pair in enumerate(task["train"], start=1):
        train_blocks.append(format_demo_block(f"Training example {idx}", pair))

    test_repr = get_grid_representations(task["test"][0]["input"])

    sections = [
        instruction,
        "",
        "Training examples:",
        "\n\n".join(train_blocks),
        "",
        "<image>",
        "Test input:",
        test_repr["dimensions"],
        f"Python List: {test_repr['python_list']}",
        "ASCII Grid:",
        test_repr["ascii_art"],
        "",
        "Output format:",
        '\\boxed{[["A","."],[".","B"]]}',
    ]
    return "\n".join(sections)


def load_task(task_path: str) -> dict[str, Any]:
    with open(task_path, encoding="utf-8") as f:
        return json.load(f)


def build_record(task_id: str, task: dict[str, Any], split: str, index: int) -> dict[str, Any]:
    test_case = task["test"][0]
    prompt = build_prompt(task)
    target_grid = test_case["output"]
    images = build_images(task)

    record = {
        "data_source": "arc-agi",
        "prompt": [{"role": "user", "content": prompt}],
        "images": images,
        "ability": "reasoning",
        "reward_model": {
            "style": "rule",
            "ground_truth": format_grid(target_grid),
        },
        "extra_info": {
            "split": split,
            "index": index,
            "task_id": task_id,
            "num_train_examples": len(task["train"]),
            "test_input": test_case["input"],
            "target_grid": target_grid,
            "symbol_test_input": int_grid_to_symbol_grid(test_case["input"]),
            "symbol_target_grid": int_grid_to_symbol_grid(target_grid),
            "raw_task": task,
        },
    }

    return record


def load_records_from_dir(data_dir: str) -> list[dict[str, Any]]:
    task_files = sorted(name for name in os.listdir(data_dir) if name.endswith(".json"))
    records = []
    for task_file in task_files:
        task_id = os.path.splitext(task_file)[0]
        task_path = os.path.join(data_dir, task_file)
        task = load_task(task_path)
        records.append(
            {
                "task_id": task_id,
                "task": task,
            }
        )
    return records


def split_tasks(
    tasks: list[dict[str, Any]], val_ratio: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")

    shuffled = list(tasks)
    random.Random(seed).shuffle(shuffled)

    if len(shuffled) <= 1 or val_ratio == 0.0:
        return shuffled, []

    val_size = max(1, int(len(shuffled) * val_ratio))
    if val_size >= len(shuffled):
        val_size = len(shuffled) - 1

    val_tasks = shuffled[:val_size]
    train_tasks = shuffled[val_size:]
    return train_tasks, val_tasks


def build_dataset(tasks: list[dict[str, Any]], split: str) -> datasets.Dataset:
    import datasets

    rows = [build_record(item["task_id"], item["task"], split=split, index=idx) for idx, item in enumerate(tasks)]
    return datasets.Dataset.from_list(rows)


def make_jsonable_example(example: dict[str, Any]) -> dict[str, Any]:
    example_copy = dict(example)
    images = example_copy.get("images")
    if images is not None:
        example_copy["images"] = [
            {
                "bytes_len": len(image["bytes"]) if isinstance(image, dict) and "bytes" in image else None,
            }
            for image in images
        ]
    return example_copy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument(
        "--local_dataset_path",
        default=DEFAULT_ARC_TRAINING_PATH,
        help="Path to ARC-AGI data/training directory containing per-task JSON files.",
    )
    parser.add_argument(
        "--local_save_dir",
        default="/mnt/bn/bes-mllm-shared/zhangyuan.kevin/verl_npu/data/arc_agi",
        help="Directory where train.parquet and test.parquet will be written.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="Fraction of tasks from the training directory to reserve as validation.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for the train/val split.")

    args = parser.parse_args()

    local_save_dir = args.local_save_dir

    local_save_dir = os.path.expanduser(local_save_dir)
    os.makedirs(local_save_dir, exist_ok=True)

    all_tasks = load_records_from_dir(args.local_dataset_path)
    train_tasks, val_tasks = split_tasks(all_tasks, val_ratio=args.val_ratio, seed=args.seed)

    train_dataset = build_dataset(train_tasks, split="train")
    val_dataset = build_dataset(val_tasks, split="test")

    train_dataset.to_parquet(os.path.join(local_save_dir, "train.parquet"))
    val_dataset.to_parquet(os.path.join(local_save_dir, "test.parquet"))

    split_manifest = {
        "source_dir": args.local_dataset_path,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "num_total_tasks": len(all_tasks),
        "num_train_tasks": len(train_tasks),
        "num_val_tasks": len(val_tasks),
        "train_task_ids": [item["task_id"] for item in train_tasks],
        "val_task_ids": [item["task_id"] for item in val_tasks],
    }
    with open(os.path.join(local_save_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    if len(train_dataset) > 0:
        with open(os.path.join(local_save_dir, "train_example.json"), "w", encoding="utf-8") as f:
            json.dump(make_jsonable_example(train_dataset[0]), f, indent=2)
    if len(val_dataset) > 0:
        with open(os.path.join(local_save_dir, "test_example.json"), "w", encoding="utf-8") as f:
            json.dump(make_jsonable_example(val_dataset[0]), f, indent=2)

    if args.hdfs_dir is not None:
        from verl.utils.hdfs_io import copy, makedirs

        makedirs(args.hdfs_dir)
        copy(src=local_save_dir, dst=args.hdfs_dir)

# python3 examples/data_preprocess/arc_agi.py --local_dataset_path ../utils/ARC-AGI/data/training --local_save_dir ~/data/arc_agi --val_ratio 0.1 --seed 42
