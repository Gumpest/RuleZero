"""Reproduce ARC validation filtering on CPU, without starting Ray or loading weights."""

from __future__ import annotations

import argparse
import faulthandler
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from .evolve import PACKAGE_DIR, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PACKAGE_DIR / "rsi_vlm.json")
    parser.add_argument("--num-proc", type=int, default=None, help="omit to filter in-process; 1 still forks")
    args = parser.parse_args()
    arc = load_config(args.config)
    output = Path(arc.output_dir)
    saved = json.loads((output / "experiment.json").read_text())["settings"]

    import datasets
    import multiprocess
    import torch
    from omegaconf import OmegaConf
    from transformers import AutoProcessor

    from verl.utils.dataset.rl_dataset import RLHFDataset
    from verl.utils.tokenizer import build_multimodal_processor_inputs

    data = OmegaConf.create(saved["data"])
    data.filter_overlong_prompts_workers = args.num_proc
    processor = AutoProcessor.from_pretrained(
        arc.initial_model, local_files_only=True, trust_remote_code=True, use_fast=True
    )
    torch.set_num_threads(min(8, torch.get_num_threads()))
    faulthandler.dump_traceback_later(60, repeat=True)
    print(f"datasets={datasets.__version__}, start_method={multiprocess.get_start_method()}, "
          f"num_proc={args.num_proc}, torch_threads={torch.get_num_threads()}", flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="arc_filter_check_") as tmp:
            # Use fresh caches so this exercises the processor, not a saved filter result.
            datasets.config.HF_DATASETS_CACHE = Path(tmp) / "datasets"
            data.cache_dir = str(Path(tmp) / "verl")
            import pyarrow.parquet as pq

            path = output / "validation.parquet"
            row = pq.read_table(path).slice(0, 1).to_pylist()[0]
            builder = SimpleNamespace(image_key=data.image_key, video_key=data.video_key,
                                      audio_key=data.get("audio_key", "audios"), processor=processor)
            messages = RLHFDataset._build_messages(builder, row, data.prompt_key)
            images, videos, audios = RLHFDataset._process_multi_modal_info(messages, data.image_patch_size, data)
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **data.apply_chat_template_kwargs
            )
            build_multimodal_processor_inputs(
                processor, text=[text], images=images, videos=videos, audio=audios,
                mm_processor_kwargs=data.mm_processor_kwargs,
            )
            print("processor warmup complete; filtering fixed validation set", flush=True)
            started = time.monotonic()
            dataset = RLHFDataset(str(path), processor.tokenizer, data, processor)
            if len(dataset) != arc.expected_val_rows:
                raise ValueError(f"expected {arc.expected_val_rows} tasks, got {len(dataset)}")
            print(f"PASS: {len(dataset)} tasks in {time.monotonic() - started:.2f}s", flush=True)
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
