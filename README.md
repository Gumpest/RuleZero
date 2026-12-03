# RuleZero

This repository contains RuleZero training source and evaluation scripts.

## Repository layout

- `verl_npu/`: the shared verl training framework and four self-evolution proposer packages.
- `utils/`: the BARC seed helpers, I-RAVEN-Mesh generator source, and Qwen3.5 tokenizer/model/processor configuration assets used by training.
- `eval/`: the existing evaluation scripts.
- `experiment_records/`: compact experiment protocols, configuration snapshots, and result summaries. These files are for reference, not for resuming a training run.
- `metadata/`: source manifests, the retention audit, and the original framework revision/change records.
- `SHA256SUMS`: checksums of the checked-in payload files.

Large datasets, model weight shards, optimizer checkpoints, trajectories, and task-memory datasets are stored separately.

## Training entry points

Run the desired entry point from `verl_npu/` in the configured training environment:

| Package | Entry point |
| --- | --- |
| ARC baseline | `bash proposer/train.sh` |
| ARC / I-RAVEN-Mesh | `bash proposer_arc_raven/train.sh` |
| ARC / I-RAVEN-Mesh / DynaMath | `bash proposer_arc_raven_math/train.sh` |
| ARC visual bridging reward | `bash proposer_arc_raven_math_visual_reward/train.sh` |

The path fields in each package's `rsi_vlm.json` are relative to the repository root; absolute paths are also supported. The shared assets are under `utils/`. Before starting a new run, provide model weights and validation data, and select a new output directory. Evaluation launchers default to `utils/modelzoo/`; `CKPT` or `MODEL_PATH` can override the checkpoint location. Historical experiment records retain their original paths for provenance.

For evaluation, see [eval/README.md](eval/README.md). For source retention and dependency details, see [metadata/verl_npu_retention_audit.md](metadata/verl_npu_retention_audit.md).
