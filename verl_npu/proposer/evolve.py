"""Configuration and CPU preflight for one persistent verl self-evolution job."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from verl.utils.project_paths import resolve_config_paths

from .barc_grounding import DEFAULT_BARC_ROOT, SeedCatalog
from .pipeline import DEFAULT_COMMON, DEFAULT_MODEL, _write_json
from .preflight import check_hf_checkpoint, check_parquet, prompt_length_report

ROOT = Path(__file__).resolve().parents[1]


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Config:
    initial_model: str = str(DEFAULT_MODEL)
    output_dir: str = str(ROOT / "proposer/runs/self_evolve_joint")
    val_file: str = str(ROOT / "data/arc_agi/test.parquet")
    rounds: int = 3
    train_steps: int = 4
    candidates: int = 1000
    min_accepted: int = 100
    max_accepted: int = 1000
    seed: int = 20260917
    expected_val_rows: int = 37
    proposer_batch_size: int = 256
    planner_weight: float = 1.0
    coder_weight: float = 2.0
    pipeline: dict = field(default_factory=dict)

    def validate(self):
        for name in ("rounds", "train_steps", "candidates", "min_accepted", "max_accepted", "expected_val_rows"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.max_accepted < self.min_accepted:
            raise ValueError("max_accepted must be >= min_accepted")
        for name in ("planner_weight", "coder_weight"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (not isinstance(self.proposer_batch_size, int)
                or self.proposer_batch_size <= 0 or self.proposer_batch_size % 2):
            raise ValueError("proposer_batch_size must be positive and even")
        for name in ("plans_per_group", "programs_per_plan"):
            size = self.pipeline.get(name, 4)
            if not isinstance(size, int) or not 2 <= size <= self.proposer_batch_size // 2:
                raise ValueError(f"{name} must be >= 2 and fit half the proposer batch")
        for name, default in (("planner_temperature", 0.9), ("coder_temperature", 0.7)):
            value = self.pipeline.get(name, default)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.pipeline.get("top_p", 1.0) != 1.0:
            raise ValueError("joint proposer training requires top_p=1 for on-policy sampling")
        # These settings are derived from the training config, never independently overridden.
        allowed = {"proposal_mode", "barc_root", "barc_seed_sha256",
                   "abstract_examples", "code_examples", "max_exemplar_chars",
                   "programs_per_plan", "plans_per_group", "planner_temperature", "coder_temperature",
                   "planner_max_tokens", "coder_max_tokens", "top_p", "api_concurrency",
                   "solver_samples", "solver_timeout", "frontier_min", "frontier_max",
                   "max_per_family", "verify_workers", "sandbox", "sandbox_timeout",
                   "sandbox_cpu_seconds", "sandbox_memory_mb", "common_path"}
        unknown = self.pipeline.keys() - allowed
        if unknown:
            raise ValueError(f"unsupported pipeline settings: {sorted(unknown)}")
        proposal_mode = self.pipeline.get("proposal_mode", "native")
        if proposal_mode not in {"native", "barc_v3"}:
            raise ValueError(f"unsupported proposal_mode: {proposal_mode}")
        if proposal_mode == "barc_v3" and not self.pipeline.get("barc_seed_sha256"):
            raise ValueError("barc_v3 requires a pinned barc_seed_sha256")


def load_config(path):
    config = Config(**resolve_config_paths(json.loads(Path(path).read_text())))
    config.validate()
    return config


def fixed_validation(config, model, data_config):
    """Freeze the actual training-length filter result, including excluded task IDs."""
    import pyarrow.parquet as pq

    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    mm = dict(data_config.get("mm_processor_kwargs", {}))
    thinking = data_config.get("apply_chat_template_kwargs", {}).get("enable_thinking", True)
    protocol = {"source_sha256": file_digest(config.val_file), "model": str(model),
                "max_prompt_length": data_config.max_prompt_length, "thinking": thinking, "mm": mm}
    report_path = output / "validation_lengths.json"
    parquet = output / "validation.parquet"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["protocol"] != protocol or file_digest(parquet) != report["parquet_sha256"]:
            raise ValueError("fixed validation changed; use a new output_dir")
    else:
        report = prompt_length_report(Path(config.val_file), Path(model), data_config.max_prompt_length, thinking, mm)
        if report["kept"] != config.expected_val_rows:
            raise ValueError(f"expected {config.expected_val_rows} validation tasks, got {report['kept']}")
        temporary = parquet.with_suffix(".tmp")
        pq.write_table(pq.read_table(config.val_file).take(report["kept_indices"]), temporary)
        temporary.replace(parquet)
        _write_json(report_path, {**report, "protocol": protocol, "parquet_sha256": file_digest(parquet)})
    if check_parquet(parquet) != config.expected_val_rows:
        raise ValueError("fixed validation row count changed")
    return parquet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "proposer/evolve.json")
    parser.add_argument("--dry-run", action="store_true", help="read-only config and file checks")
    args = parser.parse_args()
    config = load_config(args.config)
    check_hf_checkpoint(Path(config.initial_model))
    check_parquet(Path(config.val_file))
    if not Path(config.pipeline.get("common_path", DEFAULT_COMMON)).is_file():
        raise FileNotFoundError("BARC common.py not found")
    proposal = {"mode": config.pipeline.get("proposal_mode", "native")}
    if proposal["mode"] == "barc_v3":
        catalog = SeedCatalog.from_barc(Path(config.pipeline.get("barc_root", DEFAULT_BARC_ROOT)))
        expected = config.pipeline["barc_seed_sha256"]
        if catalog.source_sha256 != expected:
            raise ValueError(
                f"BARC hand-written seed checksum changed: expected {expected}, "
                f"got {catalog.source_sha256}"
            )
        proposal.update(
            handwritten_seed_count=len(catalog.records),
            handwritten_seed_sha256=catalog.source_sha256,
            generated_artifacts_used=False,
        )
    print(json.dumps({"configuration": asdict(config), "proposal": proposal,
                      "total_training_steps": config.rounds * config.train_steps,
                      "ray_platform_entrypoint": ["bash", str(ROOT / "proposer/train.sh"),
                                                  f"+arc_config={args.config.resolve()}"],
                      "rollout": "verl-managed vLLM; shared with training"}, indent=2))


if __name__ == "__main__":
    main()
