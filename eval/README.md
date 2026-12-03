# Minimal `run2.sh` evaluation bundle

This directory contains the smallest maintainable project-code closure needed
to launch the 17 benchmarks selected by `run2.sh`. It intentionally excludes
the evaluators and tests for benchmarks that are not selected by that script.

## Run

Validate the launcher without starting inference:

```bash
cd /mnt/bn/bes-mllm-shared/zhangyuan.kevin/ARC-Zero/eval
DRY_RUN=1 ./run2.sh
```

Start the full evaluation:

```bash
./run2.sh
```

The defaults use `../modelzoo/Qwen3.5-9B` and GPUs `0,1,2,3,4,5,6,7`.
They can be overridden without editing the script:

```bash
MODEL_PATH=/path/to/model GPU_IDS=0,1 ./run2.sh
```

Results are written under `evaluation/results/`; launcher logs are written
under `evaluation/launcher_logs/`.

## Layout

- `run2.sh` selects the 17 benchmarks.
- `run_inference_base_model.sh` schedules them across the requested GPUs.
- `eval_*.sh` contains the benchmark-specific commands.
- `evaluation/` contains only the Python entries and shared modules reachable
  from those commands.
- `BabyVision/` contains its three required Python files and a link to the
  existing dataset.
- `LiveCodeBench/` contains its downloader, pinned manifest, and a link to the
  existing dataset.
- Benchmark data directories are symbolic links to `../ood_eval/<benchmark>`;
  data are not duplicated.

The one exception to the local data-link path is MMSI-Bench: its runner points
directly at `../ood_eval/MMSI-Bench`, because its integrity guard deliberately
rejects a symbolic-link data root.

BabyVision evaluation code is now local to this bundle. Only its large `data/`
directory is linked to `../BabyVision/data` to avoid duplicating the dataset.

## Scope

`REQUIRED_PY_FILES.txt` is the source allowlist. Third-party packages such as
PyTorch, vLLM, Transformers, Pillow, PyArrow, NumPy, EvalPlus, OpenAI, and HTTPX
must still be present in the Python environment. Model weights and benchmark
datasets are also outside the Python source allowlist.

Do not remove the linked dataset directories from `ood_eval` while this bundle
uses them. The original `ood_eval` source has not been moved or deleted.
