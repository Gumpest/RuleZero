#!/usr/bin/env python3
"""MARVEL AVR headline inference, validation, and deterministic scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from eval_common import (
    VLLMChatGenerator,
    add_vllm_arguments,
    append_jsonl,
    atomic_write_json,
    batched,
    inference_run_metadata,
    prediction_run_metadata,
    read_json,
    read_jsonl_tolerant,
    validate_output_policy,
)
from parquet_vqa_common import (
    embedded_image_bytes,
    image_extension,
    iter_parquet_rows,
    materialize_image,
    metric,
    parquet_columns,
    parquet_paths,
    select_rows,
    sha256_file,
    verify_image_bytes,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "MARVEL"
DATASET_NAME = "MARVEL"
DATASET_SCOPE = "AVR headline 770"
DATASET_REPOSITORY = "kianasun/MARVEL"
DATASET_REVISION = "58c27b3bc11a9e23d4acbfbcde5ad7c048e3468b"
SOURCE_REPOSITORY = "1171-jpg/MARVEL_AVR"
SOURCE_REVISION = "16f7610f4037f34cb46605aa73b012de925ab5a3"
DATA_FILENAME = "marvel.parquet"
DATA_SIZE = 24_410_358
DATA_SHA256 = "1079f0152d2405d26d33d063ae1ddb2acc7dd71209d402863fda331cf64fea9f"
EXPECTED_ROWS = 770
MIN_MAX_PIXELS = 1_152_000
REQUIRED_COLUMNS = {
    "id",
    "pattern",
    "task_configuration",
    "avr_question",
    "answer",
    "image",
}
EXPECTED_PATTERN_COUNTS = {
    "2D-Geometry": 120,
    "3D-Geometry": 20,
    "Mathematical": 165,
    "Quantities": 240,
    "Spatial Relationship": 120,
    "Temporal Movement": 105,
}
EXPECTED_CONFIGURATION_COUNTS = {
    "3D": 20,
    "Group": 135,
    "Matrix": 225,
    "Sequence": 165,
    "Two-row": 225,
}
EXPECTED_ANSWER_COUNTS = {"1": 191, "2": 185, "3": 198, "4": 196}
EXPECTED_CROSS_COUNTS = {
    "2D-Geometry::Group": 30,
    "2D-Geometry::Matrix": 30,
    "2D-Geometry::Sequence": 30,
    "2D-Geometry::Two-row": 30,
    "3D-Geometry::3D": 20,
    "Mathematical::Matrix": 75,
    "Mathematical::Sequence": 15,
    "Mathematical::Two-row": 75,
    "Quantities::Group": 60,
    "Quantities::Matrix": 60,
    "Quantities::Sequence": 60,
    "Quantities::Two-row": 60,
    "Spatial Relationship::Group": 30,
    "Spatial Relationship::Matrix": 30,
    "Spatial Relationship::Sequence": 30,
    "Spatial Relationship::Two-row": 30,
    "Temporal Movement::Group": 15,
    "Temporal Movement::Matrix": 30,
    "Temporal Movement::Sequence": 30,
    "Temporal Movement::Two-row": 30,
}


def _paths(data_root: Path, data_files: list[Path] | None) -> list[Path]:
    return parquet_paths(data_root, DATA_FILENAME, data_files)


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"MARVEL {field} must be an integer, got bool")
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"MARVEL {field} must be an integer: {value!r}") from error
    if str(value).strip() not in {str(number), f"{number}.0"}:
        raise ValueError(f"MARVEL {field} must be an integer: {value!r}")
    return number


def _distribution(examples: Iterable[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[field]) for row in examples).items()))


def dataset_statistics(examples: list[dict[str, Any]]) -> dict[str, Any]:
    cross = Counter(
        f"{row['pattern']}::{row['task_configuration']}" for row in examples
    )
    return {
        "rows": len(examples),
        "id_min": min((row["id"] for row in examples), default=None),
        "id_max": max((row["id"] for row in examples), default=None),
        "unique_ids": len({row["id"] for row in examples}),
        "pattern_counts": _distribution(examples, "pattern"),
        "task_configuration_counts": _distribution(examples, "task_configuration"),
        "answer_counts": _distribution(examples, "answer"),
        "pattern_x_task_configuration_counts": dict(sorted(cross.items())),
    }


def validate_official_statistics(examples: list[dict[str, Any]]) -> None:
    stats = dataset_statistics(examples)
    expected = {
        "rows": EXPECTED_ROWS,
        "id_min": 1,
        "id_max": EXPECTED_ROWS,
        "unique_ids": EXPECTED_ROWS,
        "pattern_counts": EXPECTED_PATTERN_COUNTS,
        "task_configuration_counts": EXPECTED_CONFIGURATION_COUNTS,
        "answer_counts": EXPECTED_ANSWER_COUNTS,
        "pattern_x_task_configuration_counts": EXPECTED_CROSS_COUNTS,
    }
    if {row["id"] for row in examples} != set(range(1, EXPECTED_ROWS + 1)):
        raise ValueError("MARVEL IDs must be exactly the integers 1 through 770")
    differences = {
        key: {"expected": value, "actual": stats[key]}
        for key, value in expected.items()
        if stats[key] != value
    }
    if differences:
        raise ValueError(
            "MARVEL official statistics mismatch: "
            + json.dumps(differences, sort_keys=True)
        )


def load_examples(
    data_root: Path,
    data_files: list[Path] | None = None,
    *,
    include_images: bool = False,
) -> list[dict[str, Any]]:
    paths = _paths(data_root, data_files)
    missing = REQUIRED_COLUMNS - parquet_columns(paths)
    if missing:
        raise ValueError(f"MARVEL Parquet is missing columns: {sorted(missing)}")
    columns = sorted(REQUIRED_COLUMNS if include_images else REQUIRED_COLUMNS - {"image"})
    examples: list[dict[str, Any]] = []
    for raw in iter_parquet_rows(paths, columns):
        identifier = _integer(raw["id"], "id")
        answer = _integer(raw["answer"], "answer")
        pattern = str(raw["pattern"] or "").strip()
        configuration = str(raw["task_configuration"] or "").strip()
        question = str(raw["avr_question"] or "").strip()
        if answer not in {1, 2, 3, 4}:
            raise ValueError(f"MARVEL id={identifier} answer is not in 1..4: {answer}")
        if not pattern or not configuration or not question:
            raise ValueError(f"MARVEL id={identifier} has empty required text")
        row: dict[str, Any] = {
            "id": identifier,
            "pattern": pattern,
            "task_configuration": configuration,
            "avr_question": question,
            "answer": str(answer),
        }
        if include_images:
            row["image"] = raw["image"]
        examples.append(row)
    ids = [row["id"] for row in examples]
    duplicates = sorted(key for key, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"MARVEL IDs are not unique: {duplicates[:5]}")
    if data_files is None:
        validate_official_statistics(examples)
    return examples


def build_prompt(example: dict[str, Any]) -> str:
    """Return only the published AVR question, without labels or explanation."""
    return str(example["avr_question"])


def resolve_image(data_root: Path, example: dict[str, Any]) -> Path:
    return materialize_image(data_root, str(example["id"]), example.get("image"))


def _prediction_row(example: dict[str, Any], response: str) -> dict[str, Any]:
    return {
        "id": example["id"],
        "pattern": example["pattern"],
        "task_configuration": example["task_configuration"],
        "response": str(response).strip(),
    }


def _validate_inference_protocol(args: argparse.Namespace) -> None:
    if not args.enable_thinking or args.disable_thinking:
        raise ValueError("The MARVEL Qwen3.5 profile requires --enable-thinking")
    expected = {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 32768,
    }
    for name, value in expected.items():
        if getattr(args, name) != value:
            raise ValueError(f"MARVEL Qwen3.5 thinking profile requires {name}={value}")
    if args.max_model_len < 131072:
        raise ValueError("MARVEL Qwen3.5 thinking profile requires --max-model-len >= 131072")
    if args.max_pixels < MIN_MAX_PIXELS:
        raise ValueError(f"MARVEL --max-pixels must be at least {MIN_MAX_PIXELS}")
    if args.max_images_per_prompt != 1:
        raise ValueError("MARVEL uses exactly one puzzle image per prompt")


def run_inference(args: argparse.Namespace) -> None:
    _validate_inference_protocol(args)
    root = args.data_root.resolve()
    all_examples = load_examples(root, args.data_file, include_images=True)
    examples = select_rows(all_examples, args.start_index, args.max_samples)
    partial = validate_output_policy(args.output, args.resume, args.overwrite)
    completed: dict[int, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("MARVEL prediction JSON must be an array")
        completed.update({_integer(row.get("id"), "prediction id"): row for row in final})
    if args.resume:
        completed.update(
            {
                _integer(row.get("id"), "prediction id"): row
                for row in read_jsonl_tolerant(partial)
            }
        )
    selected_ids = {row["id"] for row in examples}
    foreign = set(completed) - selected_ids
    if foreign:
        raise ValueError(f"Resume file contains MARVEL IDs outside this run: {sorted(foreign)[:5]}")
    pending = [row for row in examples if row["id"] not in completed]
    print(
        f"MARVEL AVR: total={len(examples)} completed={len(completed)} "
        f"pending={len(pending)}"
    )
    if pending:
        generator = VLLMChatGenerator(args)
        for batch in batched(pending, args.batch_size):
            requests = [
                {"prompt": build_prompt(row), "image_path": resolve_image(root, row)}
                for row in batch
            ]
            responses = generator.generate(requests)
            checkpoint = [
                _prediction_row(row, response)
                for row, response in zip(batch, responses, strict=True)
            ]
            completed.update({row["id"]: row for row in checkpoint})
            append_jsonl(partial, checkpoint)
    ordered = [completed[row["id"]] for row in examples]
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    atomic_write_json(
        Path(str(args.output) + ".run.json"),
        inference_run_metadata(
            args,
            benchmark=DATASET_NAME,
            protocol={
                "scope": DATASET_SCOPE,
                "selected_count": len(examples),
                "start_index": args.start_index,
                "dataset_revision": DATASET_REVISION,
                "data_sha256": DATA_SHA256,
                "source_revision": SOURCE_REVISION,
                "prompt": "verbatim avr_question only",
                "answer_space": "integer choices 1 through 4",
                "paper_aligned": True,
                "official_comparable": False,
                "official_comparable_reason": "no GPT-4 extraction fallback",
            },
        ),
    )
    print(f"Saved {len(ordered)} MARVEL predictions to {args.output}")


_ANSWER_RE = re.compile(
    r"(?is)\b(?:final\s+)?answer\s*[\"']?\s*(?:is|:|=|-)?\s*"
    r"(?:the\s+)?(?:choice|option)?\s*#?\s*[\(\[\{\"']?\s*([1-4])"
)
_CHOICE_RE = re.compile(
    r"(?is)\b(?:choice|option)\s*(?:is|:|=|-)?\s*#?\s*[\(\[\{]?\s*([1-4])"
)
_SELECT_RE = re.compile(
    r"(?is)\b(?:choose|select|pick)\s*(?:choice|option)?\s*#?\s*[\(\[\{]?\s*([1-4])"
)
_BOXED_RE = re.compile(r"(?is)\\boxed\s*\{\s*([1-4])\s*\}")
_BARE_RE = re.compile(r"\A\s*[\(\[\{]?\s*([1-4])\s*[\)\]\}]?[.!]?\s*\Z")


def extract_answer(response: Any) -> int | None:
    text = str(response or "").strip()
    if not text:
        return None
    for pattern in (_ANSWER_RE, _CHOICE_RE, _SELECT_RE, _BOXED_RE, _BARE_RE):
        matches = pattern.findall(text)
        if matches:
            return int(matches[-1])
    return None


def _group_metrics(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: defaultdict[str, list[bool]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(bool(row["correct"]))
    return {name: metric(flags) for name, flags in sorted(groups.items())}


def calculate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cross: defaultdict[str, defaultdict[str, list[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        cross[row["pattern"]][row["task_configuration"]].append(bool(row["correct"]))
    return {
        "overall": metric(bool(row["correct"]) for row in rows),
        "pattern": _group_metrics(rows, "pattern"),
        "task_configuration": _group_metrics(rows, "task_configuration"),
        "pattern_x_task_configuration": {
            pattern: {
                configuration: metric(flags)
                for configuration, flags in sorted(configurations.items())
            }
            for pattern, configurations in sorted(cross.items())
        },
        "extraction_coverage": metric(row["extraction"] is not None for row in rows),
    }


def run_scoring(args: argparse.Namespace) -> None:
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list):
        raise ValueError("MARVEL predictions must be a JSON array")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Score output exists; use --overwrite: {args.output}")
    metadata = prediction_run_metadata(args.predictions)
    if metadata is not None and metadata.get("benchmark") != DATASET_NAME:
        raise ValueError("Prediction metadata is not for MARVEL")

    # Reload labels from the pinned parquet. Prediction-side labels are ignored.
    examples = load_examples(args.data_root.resolve(), args.data_file)
    truth = {row["id"]: row for row in examples}
    prediction_ids = [_integer(row.get("id"), "prediction id") for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("MARVEL predictions contain duplicate IDs")
    unknown = set(prediction_ids) - set(truth)
    if unknown:
        raise ValueError(f"MARVEL predictions contain unknown IDs: {sorted(unknown)[:5]}")
    scored: list[dict[str, Any]] = []
    for prediction_id, prediction in zip(prediction_ids, predictions, strict=True):
        example = truth[prediction_id]
        response = str(
            prediction.get("response", prediction.get("prediction", ""))
        ).strip()
        row = _prediction_row(example, response)
        row["answer"] = example["answer"]
        row["extraction"] = extract_answer(response)
        row["submitted"] = True
        row["correct"] = row["extraction"] == int(example["answer"])
        scored.append(row)
    atomic_write_json(args.output, scored)

    metrics = calculate_metrics(scored)
    complete = set(prediction_ids) == set(truth) and len(prediction_ids) == len(examples)
    metrics["evaluation_protocol"] = {
        "benchmark": DATASET_NAME,
        "scope": DATASET_SCOPE,
        "metric": "exact numeric-choice accuracy",
        "answer_space": "1..4",
        "paper_aligned": True,
        "official_comparable": False,
        "official_comparable_reason": (
            "The paper used a GPT-4 extraction fallback; this evaluator uses only "
            "deterministic regex extraction."
        ),
        "gpt4_fallback": False,
        "parse_failures_counted_incorrect": True,
        "official_dataset_complete": len(examples) == EXPECTED_ROWS,
        "predictions_complete": complete,
        "dataset_revision": DATASET_REVISION,
        "data_sha256": DATA_SHA256,
        "source_revision": SOURCE_REVISION,
    }
    metrics["inference_run"] = metadata
    atomic_write_json(args.metrics, metrics)
    overall = metrics["overall"]
    coverage = metrics["extraction_coverage"]
    print(
        f"MARVEL AVR accuracy: {overall['accuracy'] * 100:.2f}% "
        f"({overall['correct']}/{overall['total']}); extraction coverage: "
        f"{coverage['accuracy'] * 100:.2f}%"
    )


def run_validation(args: argparse.Namespace) -> None:
    root = args.data_root.resolve()
    paths = _paths(root, args.data_file)
    if args.data_file is None:
        path = paths[0]
        if path.stat().st_size != DATA_SIZE:
            raise ValueError(f"MARVEL size mismatch: expected {DATA_SIZE}, got {path.stat().st_size}")
        digest = sha256_file(path)
        if digest != DATA_SHA256:
            raise ValueError(f"MARVEL SHA-256 mismatch: expected {DATA_SHA256}, got {digest}")
    examples = load_examples(root, args.data_file, include_images=True)
    image_formats: Counter[str] = Counter()
    decoded_image_bytes = 0
    image_sha256: dict[str, str] = {}
    for row in examples:
        raw = embedded_image_bytes(row["image"], example_id=str(row["id"]))
        decoded_image_bytes += len(raw)
        image_extension(raw)
        image_formats[verify_image_bytes(raw, example_id=str(row["id"]))] += 1
        image_sha256[str(row["id"])] = hashlib.sha256(raw).hexdigest()
        if args.materialize_images:
            materialize_image(root, str(row["id"]), row["image"])
    if args.data_file is None and dict(image_formats) != {"png": EXPECTED_ROWS}:
        raise ValueError(f"Expected {EXPECTED_ROWS} PNG images, got {dict(image_formats)}")
    manifest = {
        "benchmark": DATASET_NAME,
        "scope": DATASET_SCOPE,
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": DATASET_REVISION,
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "rows": len(examples),
        "file": {
            "path": (
                str(paths[0].relative_to(root))
                if len(paths) == 1 and paths[0].is_relative_to(root)
                else str(paths[0])
            ),
            "size": paths[0].stat().st_size,
            "sha256": sha256_file(paths[0]),
        },
        **dataset_statistics(examples),
        "image_formats": dict(sorted(image_formats.items())),
        "decoded_image_bytes": decoded_image_bytes,
        "image_sha256": image_sha256,
        "images_materialized": args.materialize_images,
        "metric": "exact numeric-choice accuracy with deterministic extraction",
        "paper_aligned": True,
        "official_comparable": False,
        "license": "Apache-2.0",
    }
    atomic_write_json(args.output, manifest)
    print(f"Validated {len(examples)} MARVEL AVR rows and saved {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate MARVEL AVR predictions")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--data-file", type=Path, action="append")
    infer.set_defaults(
        func=run_inference,
        enable_thinking=True,
        disable_thinking=False,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        max_tokens=32768,
        max_model_len=131072,
        min_pixels=64 * 28 * 28,
        max_pixels=MIN_MAX_PIXELS,
        max_images_per_prompt=1,
    )

    score = subparsers.add_parser("score", help="Score MARVEL AVR predictions")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument("--data-file", type=Path, action="append")
    score.add_argument("--overwrite", action="store_true")
    score.set_defaults(func=run_scoring)

    validate = subparsers.add_parser("validate", help="Validate pinned MARVEL data")
    validate.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    validate.add_argument("--data-file", type=Path, action="append")
    validate.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "manifest.json")
    validate.add_argument("--materialize-images", action="store_true")
    validate.set_defaults(func=run_validation)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
