"""Data and checkpoint checks used before spending accelerator time."""

from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq


def check_parquet(path: Path, minimum: int = 1) -> int:
    metadata = pq.read_metadata(path)
    if metadata.num_rows < minimum:
        raise ValueError(f"{path}: {metadata.num_rows} rows, need at least {minimum}")
    required = {"prompt", "images", "reward_model"}
    if not required.issubset(pq.read_schema(path).names):
        raise ValueError(f"{path}: missing RL validation columns {required}")
    return metadata.num_rows


def check_hf_checkpoint(path: Path) -> Path:
    """Require metadata and every shard named by the HF weight index."""
    for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json"):
        json.loads((path / name).read_text())
    if not (path / "tokenizer.json").is_file():
        raise ValueError(f"missing tokenizer.json: {path}")
    indices = [path / "model.safetensors.index.json", path / "pytorch_model.bin.index.json"]
    index = next((p for p in indices if p.is_file()), None)
    if index:
        shards = set(json.loads(index.read_text())["weight_map"].values())
    else:
        shards = {p.name for p in (path / "model.safetensors", path / "pytorch_model.bin") if p.is_file()}
    if not shards:
        raise ValueError(f"no HF weights: {path}")
    for name in shards:
        shard = path / name
        if not shard.is_file() or shard.stat().st_size == 0:
            raise ValueError(f"missing or empty HF shard: {shard}")
    return path


def prompt_length_report(path: Path, model: Path, max_length: int, thinking: bool, mm_kwargs: dict) -> dict:
    """Measure the same vision/text inputs used by training's length filter."""
    from PIL import Image
    from transformers import AutoProcessor

    from .arc import multimodal_messages

    processor = AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    table = pq.read_table(path)
    rows = table.to_pylist()
    lengths = []
    for row in rows:
        if len(row["prompt"]) != 1 or row["prompt"][0]["role"] != "user":
            raise ValueError(f"expected a single user validation prompt: {path}")
        messages = multimodal_messages(
            row["prompt"][0]["content"], row["images"], processor.image_processor.patch_size
        )
        images = []
        for message in messages:
            for index, block in enumerate(message["content"]):
                if block["type"] == "image_url":
                    image = Image.open(BytesIO(base64.b64decode(block["image_url"]["url"].split(",", 1)[1])))
                    images.append(image)
                    message["content"][index] = {"type": "image", "image": image}
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        inputs = processor(text=[text], images=images, return_tensors="pt", **mm_kwargs)
        lengths.append(int(inputs["input_ids"].shape[-1]))
    kept = [i for i, length in enumerate(lengths) if length <= max_length]
    dropped = [i for i, length in enumerate(lengths) if length > max_length]
    return {"source": str(path), "total": len(rows), "kept": len(kept),
            "kept_indices": kept, "dropped_indices": dropped,
            "dropped_tasks": [{"index": i, "task_id": (rows[i].get("extra_info") or {}).get("task_id"),
                               "tokens": lengths[i]} for i in dropped],
            "max_prompt_length": max_length, "lengths": lengths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-file", type=Path, required=True)
    parser.add_argument("--min-train-rows", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps({"train_rows": check_parquet(args.train_file, args.min_train_rows),
                      "val_rows": check_parquet(args.val_file)}, indent=2))


if __name__ == "__main__":
    main()
