"""Configuration and CPU preflight for one persistent verl self-evolution job."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from verl.utils.project_paths import resolve_config_paths

from .barc_grounding import DEFAULT_BARC_ROOT, SeedCatalog
from .mathvista import (
    MATHVISTA_BENCHMARK,
    MATHVISTA_DATA_REVISION,
    MATHVISTA_EVALUATOR_REVISION,
    MATHVISTA_SCORING_PROTOCOL,
    MATHVISTA_SPLIT,
    build_validation_table,
    validate_source as validate_mathvista_source,
)
from .pipeline import DEFAULT_COMMON, DEFAULT_MODEL, _write_json
from .preflight import check_hf_checkpoint, check_parquet, prompt_length_report
from .raven_pipeline import validate_generator
from .task_adapters import TASK_ARC, TASK_DYNAMATH, TASK_RAVEN, TASKS

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_MATHVISTA_FILE = (
    ROOT.parent
    / "utils/ood_eval/MathVista/data/testmini-00000-of-00001-725687bf7a18d64b.parquet"
)


def _default_validation() -> dict:
    return {
        "benchmark": MATHVISTA_BENCHMARK,
        "split": MATHVISTA_SPLIT,
        "data_revision": MATHVISTA_DATA_REVISION,
        "evaluator_revision": MATHVISTA_EVALUATOR_REVISION,
        "scoring_protocol": MATHVISTA_SCORING_PROTOCOL,
    }


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Config:
    initial_model: str = str(DEFAULT_MODEL)
    output_dir: str = str(PACKAGE_DIR / "runs/self_evolve_joint")
    val_file: str = str(DEFAULT_MATHVISTA_FILE)
    rounds: int = 3
    train_steps: int = 4
    candidates: int = 1000
    min_accepted: int = 100
    max_accepted: int = 1000
    seed: int = 20260917
    expected_val_rows: int = 1000
    proposer_batch_size: int = 256
    planner_weight: float = 1.0
    coder_weight: float = 2.0
    tasks: dict = field(default_factory=dict)
    train_mix_ratio: dict = field(default_factory=dict)
    validation: dict = field(default_factory=_default_validation)
    pipeline: dict = field(default_factory=dict)

    def task_configs(self) -> dict[str, dict]:
        """Return normalized active tasks; an absent map preserves ARC-only configs."""
        if not self.tasks:
            return {TASK_ARC: {"candidates": self.candidates}}
        return {
            name: dict(settings) if isinstance(settings, dict) else settings
            for name, settings in self.tasks.items()
        }

    def train_mix_ratios(self) -> dict[str, int]:
        """Return the requested accepted-data ratio, defaulting to equal task shares."""
        tasks = self.task_configs()
        return dict(self.train_mix_ratio) if self.train_mix_ratio else {
            name: 1 for name in tasks
        }

    def validate(self):
        for name in ("rounds", "train_steps", "min_accepted", "max_accepted", "expected_val_rows"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not isinstance(self.tasks, dict):
            raise ValueError("tasks must be an object keyed by task type")
        if not isinstance(self.train_mix_ratio, dict):
            raise ValueError("train_mix_ratio must be an object keyed by active task")
        if not isinstance(self.validation, dict):
            raise ValueError("validation must be an object")
        validation_options = {
            "benchmark", "split", "data_revision", "evaluator_revision", "scoring_protocol"
        }
        unknown_validation = self.validation.keys() - validation_options
        if unknown_validation:
            raise ValueError(f"unsupported validation settings: {sorted(unknown_validation)}")
        benchmark = self.validation.get("benchmark", "verl_rl_schema")
        if benchmark not in {"verl_rl_schema", MATHVISTA_BENCHMARK}:
            raise ValueError(f"unsupported validation benchmark: {benchmark}")
        if benchmark == MATHVISTA_BENCHMARK:
            expected = {
                "split": MATHVISTA_SPLIT,
                "data_revision": MATHVISTA_DATA_REVISION,
                "evaluator_revision": MATHVISTA_EVALUATOR_REVISION,
                "scoring_protocol": MATHVISTA_SCORING_PROTOCOL,
            }
            for name, value in expected.items():
                if self.validation.get(name) != value:
                    raise ValueError(f"MathVista validation requires {name}={value!r}")
        unknown_tasks = self.tasks.keys() - TASKS
        if unknown_tasks:
            raise ValueError(f"unsupported tasks: {sorted(unknown_tasks)}")
        active_tasks = set(self.task_configs())
        if len(active_tasks) > 1 and not self.train_mix_ratio:
            raise ValueError("multi-task training requires an explicit train_mix_ratio")
        if self.train_mix_ratio and set(self.train_mix_ratio) != active_tasks:
            missing = sorted(active_tasks - self.train_mix_ratio.keys())
            extra = sorted(self.train_mix_ratio.keys() - active_tasks)
            raise ValueError(
                "train_mix_ratio keys must exactly match active tasks; "
                f"missing={missing}, extra={extra}"
            )
        for task, ratio in self.train_mix_ratios().items():
            if not isinstance(ratio, int) or isinstance(ratio, bool) or ratio < 1:
                raise ValueError(f"train_mix_ratio.{task} must be a positive integer")
        task_options = {
            "candidates",
            "raven_generator_root", "raven_generator_commit", "raven_validation_seeds",
            "dynamath_demo_count", "dynamath_validation_seeds",
            "feedback_repair",
            "planner_temperature", "coder_temperature",
        }
        for task, settings in self.task_configs().items():
            if not isinstance(settings, dict):
                raise ValueError(f"tasks.{task} must be an object")
            unknown = settings.keys() - task_options
            if unknown:
                raise ValueError(f"unsupported settings for tasks.{task}: {sorted(unknown)}")
            candidates = settings.get("candidates")
            if not isinstance(candidates, int) or isinstance(candidates, bool) or candidates < 1:
                raise ValueError(f"tasks.{task}.candidates must be a positive integer")
            if task == TASK_ARC and settings.keys() - {"candidates"}:
                raise ValueError("tasks.arc only supports candidates")
            if task == TASK_RAVEN:
                seeds = settings.get("raven_validation_seeds", self.pipeline.get("raven_validation_seeds", 4))
                if not isinstance(seeds, int) or isinstance(seeds, bool) or seeds < 2:
                    raise ValueError("raven_validation_seeds must be an integer >= 2")
                commit = settings.get(
                    "raven_generator_commit", self.pipeline.get("raven_generator_commit", "")
                )
                if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
                    raise ValueError("I-RAVEN-Mesh requires a pinned 40-character generator commit")
            if task == TASK_DYNAMATH:
                demo_count = settings.get("dynamath_demo_count", self.pipeline.get("dynamath_demo_count", 3))
                validation_seeds = settings.get(
                    "dynamath_validation_seeds", self.pipeline.get("dynamath_validation_seeds", 4)
                )
                feedback_repair = settings.get(
                    "feedback_repair", self.pipeline.get("feedback_repair", False)
                )
                if not isinstance(demo_count, int) or isinstance(demo_count, bool) or not 2 <= demo_count <= 5:
                    raise ValueError("dynamath_demo_count must be an integer in [2, 5]")
                if (not isinstance(validation_seeds, int) or isinstance(validation_seeds, bool)
                        or validation_seeds < 2):
                    raise ValueError("dynamath_validation_seeds must be an integer >= 2")
                if feedback_repair:
                    raise ValueError(
                        "DynaMath V3 disables feedback_repair to preserve its semantic envelope"
                    )
                for name, default in (("planner_temperature", 0.4), ("coder_temperature", 1.0)):
                    value = settings.get(name, self.pipeline.get(name, default))
                    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                        raise ValueError(f"tasks.dynamath.{name} must be finite and positive")
        if self.min_accepted < len(self.task_configs()) or self.max_accepted < len(self.task_configs()):
            raise ValueError("min_accepted and max_accepted must allow at least one row per active task")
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
        if not isinstance(self.pipeline.get("feedback_repair", False), bool):
            raise ValueError("feedback_repair must be a boolean")
        repair_temperature = self.pipeline.get("repair_temperature", 0.3)
        repair_top_p = self.pipeline.get("repair_top_p", 1.0)
        repair_max_tokens = self.pipeline.get("repair_max_tokens", 8192)
        if (not isinstance(repair_temperature, (int, float)) or isinstance(repair_temperature, bool)
                or not math.isfinite(repair_temperature) or repair_temperature <= 0):
            raise ValueError("repair_temperature must be finite and positive")
        if (not isinstance(repair_top_p, (int, float)) or isinstance(repair_top_p, bool)
                or not math.isfinite(repair_top_p) or not 0 < repair_top_p <= 1):
            raise ValueError("repair_top_p must be finite and in (0, 1]")
        if not isinstance(repair_max_tokens, int) or isinstance(repair_max_tokens, bool) or repair_max_tokens < 1:
            raise ValueError("repair_max_tokens must be a positive integer")
        # These settings are derived from the training config, never independently overridden.
        allowed = {"proposal_mode", "barc_root", "barc_seed_sha256",
                   "abstract_examples", "code_examples", "max_exemplar_chars",
                   "programs_per_plan", "plans_per_group", "planner_temperature", "coder_temperature",
                   "planner_max_tokens", "coder_max_tokens", "top_p", "api_concurrency",
                   "solver_samples", "solver_timeout", "frontier_min", "frontier_max",
                   "max_per_family", "verify_workers", "sandbox", "sandbox_timeout",
                   "sandbox_cpu_seconds", "sandbox_memory_mb", "common_path",
                   "raven_generator_root", "raven_generator_commit", "raven_validation_seeds",
                   "dynamath_demo_count", "dynamath_validation_seeds",
                   "feedback_repair", "repair_temperature", "repair_top_p", "repair_max_tokens"}
        unknown = self.pipeline.keys() - allowed
        if unknown:
            raise ValueError(f"unsupported pipeline settings: {sorted(unknown)}")
        proposal_mode = self.pipeline.get("proposal_mode", "native")
        if proposal_mode not in {"native", "barc_v3"}:
            raise ValueError(f"unsupported proposal_mode: {proposal_mode}")
        if TASK_ARC in self.task_configs() and proposal_mode == "barc_v3" and not self.pipeline.get("barc_seed_sha256"):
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
    benchmark = config.validation.get("benchmark", "verl_rl_schema")
    protocol = {
        "benchmark": benchmark,
        "validation": config.validation,
        "source_sha256": file_digest(config.val_file),
        "model": str(model),
        "max_prompt_length": data_config.max_prompt_length,
        "thinking": thinking,
        "mm": mm,
    }
    if benchmark == MATHVISTA_BENCHMARK:
        protocol["converter_sha256"] = file_digest(Path(__file__).with_name("mathvista.py"))
    report_path = output / "validation_lengths.json"
    parquet = output / "validation.parquet"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["protocol"] != protocol or file_digest(parquet) != report["parquet_sha256"]:
            raise ValueError("fixed validation changed; use a new output_dir")
    else:
        if benchmark == MATHVISTA_BENCHMARK:
            source_table = build_validation_table(Path(config.val_file))
            validation_input = output / ".mathvista_validation_input.tmp.parquet"
            pq.write_table(source_table, validation_input)
        else:
            source_table = pq.read_table(config.val_file)
            validation_input = Path(config.val_file)
        try:
            report = prompt_length_report(
                validation_input, Path(model), data_config.max_prompt_length, thinking, mm
            )
        finally:
            if benchmark == MATHVISTA_BENCHMARK:
                validation_input.unlink(missing_ok=True)
        if report["kept"] != config.expected_val_rows:
            raise ValueError(f"expected {config.expected_val_rows} validation tasks, got {report['kept']}")
        temporary = parquet.with_suffix(".tmp")
        pq.write_table(source_table.take(report["kept_indices"]), temporary)
        temporary.replace(parquet)
        report["source"] = str(config.val_file)
        _write_json(report_path, {**report, "protocol": protocol, "parquet_sha256": file_digest(parquet)})
    if check_parquet(parquet) != config.expected_val_rows:
        raise ValueError("fixed validation row count changed")
    return parquet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PACKAGE_DIR / "rsi_vlm.json")
    parser.add_argument("--dry-run", action="store_true", help="read-only config and file checks")
    args = parser.parse_args()
    config = load_config(args.config)
    check_hf_checkpoint(Path(config.initial_model))
    if config.validation.get("benchmark") == MATHVISTA_BENCHMARK:
        validate_mathvista_source(Path(config.val_file), config.expected_val_rows)
    else:
        check_parquet(Path(config.val_file))
    task_configs = config.task_configs()
    if TASK_ARC in task_configs and not Path(config.pipeline.get("common_path", DEFAULT_COMMON)).is_file():
        raise FileNotFoundError("BARC common.py not found")
    proposal = {}
    if TASK_ARC in task_configs:
        proposal[TASK_ARC] = {"mode": config.pipeline.get("proposal_mode", "native")}
    if TASK_ARC in task_configs and proposal[TASK_ARC]["mode"] == "barc_v3":
        catalog = SeedCatalog.from_barc(Path(config.pipeline.get("barc_root", DEFAULT_BARC_ROOT)))
        expected = config.pipeline["barc_seed_sha256"]
        if catalog.source_sha256 != expected:
            raise ValueError(
                f"BARC hand-written seed checksum changed: expected {expected}, "
                f"got {catalog.source_sha256}"
            )
        proposal[TASK_ARC].update(
            handwritten_seed_count=len(catalog.records),
            handwritten_seed_sha256=catalog.source_sha256,
            generated_artifacts_used=False,
        )
    if TASK_RAVEN in task_configs:
        raven = {**config.pipeline, **task_configs[TASK_RAVEN]}
        root = Path(raven.get("raven_generator_root", ROOT.parent / "utils/I-RAVEN-Mesh"))
        proposal[TASK_RAVEN] = {
            "choices": 8,
            "generator_root": str(root),
            "generator_commit": raven.get("raven_generator_commit", ""),
            "generator_sha256": validate_generator(root, raven["raven_generator_commit"]),
        }
    if TASK_DYNAMATH in task_configs:
        from .dynamath_pipeline import validator_digest

        math_settings = {**config.pipeline, **task_configs[TASK_DYNAMATH]}
        proposal[TASK_DYNAMATH] = {
            "mode": "dynamath_constrained_choice_v3",
            "freedom_score": "3/5",
            "renderer": "trusted_dynamath_renderer_v1",
            "renderer_sha256": validator_digest(),
            "demo_count": math_settings.get("dynamath_demo_count", 3),
            "validation_seeds": math_settings.get("dynamath_validation_seeds", 4),
            "answer_type": "integer",
        }
    print(json.dumps({"configuration": asdict(config), "proposal": proposal,
                      "validation": {"benchmark": config.validation.get("benchmark", "verl_rl_schema"),
                                     "source": config.val_file,
                                     "expected_rows": config.expected_val_rows},
                      "total_training_steps": config.rounds * config.train_steps,
                      "ray_platform_entrypoint": ["bash", str(PACKAGE_DIR / "train.sh"),
                                                  f"+arc_config={args.config.resolve()}"],
                      "rollout": "verl-managed vLLM; shared with training"}, indent=2))


if __name__ == "__main__":
    main()
