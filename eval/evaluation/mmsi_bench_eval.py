#!/usr/bin/env python3
"""Pinned MMSI-Bench validation, inference, and regex-only scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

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
    select_rows,
    sha256_file,
    verify_image_bytes,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "MMSI-Bench"
DATA_FILENAME = "MMSI_Bench.parquet"
DEFAULT_MANIFEST = DEFAULT_DATA_ROOT / "manifest.json"

DATASET_REPOSITORY = "RunsenXu/MMSI-Bench"
DATASET_REVISION = "ec7c92bfaf7728fcca1d61e3e224e190af309436"
DATASET_FILE_SIZE = 704_672_176
DATASET_SHA256 = "72a9c94699ca88f3eba79f330ab28965ee537bccd7cbf563265982a6ff8b74b4"
OFFICIAL_REPOSITORY = "InternRobotics/MMSI-Bench"
OFFICIAL_REVISION = "13e58a2b8b30d880d7e8a1e4a6aa1c0feda94cac"

EXPECTED_ROWS = 1_000
EXPECTED_IDS = set(range(EXPECTED_ROWS))
EXPECTED_QUESTION_TYPE_COUNTS = {
    "Attribute (Appr.)": 66,
    "Attribute (Meas.)": 64,
    "MSR": 198,
    "Motion (Cam.)": 74,
    "Motion (Obj.)": 76,
    "Positional Relationship (Cam.–Cam.)": 93,
    "Positional Relationship (Cam.–Obj.)": 86,
    "Positional Relationship (Cam.–Reg.)": 83,
    "Positional Relationship (Obj.–Obj.)": 94,
    "Positional Relationship (Obj.–Reg.)": 85,
    "Positional Relationship (Reg.–Reg.)": 81,
}
EXPECTED_DIFFICULTY_COUNTS = {"easy": 334, "medium": 333, "hard": 333}
EXPECTED_IMAGE_COUNT_DISTRIBUTION = {
    2: 810,
    3: 58,
    4: 40,
    5: 19,
    6: 38,
    7: 15,
    8: 15,
    9: 2,
    10: 3,
}
EXPECTED_IMAGE_SLOTS = 2_550
EXPECTED_UNIQUE_DECODED_IMAGES = 1_987

REQUIRED_COLUMNS = (
    "id",
    "images",
    "question_type",
    "question",
    "answer",
    "thought",
    "mean_normed_duration_seconds",
    "difficulty",
)
PREDICTION_FIELDS = ("id", "question_type", "difficulty", "response")
FORBIDDEN_PREDICTION_FIELDS = {"answer", "thought", "images"}
DIRECT_PROMPT_SUFFIX = (
    "Answer with the option's letter from the given choices directly. "
    "Enclose the option's letter within ``."
)


def _data_path(data_root: Path, data_file: Path | None) -> Path:
    path = Path(data_file).resolve() if data_file is not None else data_root / "data" / DATA_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"MMSI-Bench Parquet file does not exist: {path}")
    return path


def _validate_schema(path: Path) -> dict[str, str]:
    schema = pq.ParquetFile(path).schema_arrow
    if tuple(schema.names) != REQUIRED_COLUMNS:
        raise ValueError(
            "MMSI-Bench schema mismatch: "
            f"expected {list(REQUIRED_COLUMNS)}, got {schema.names}"
        )
    fields = {field.name: field.type for field in schema}
    valid = {
        "id": pa.types.is_int64(fields["id"]),
        "images": pa.types.is_list(fields["images"])
        and pa.types.is_binary(fields["images"].value_type),
        "question_type": pa.types.is_string(fields["question_type"]),
        "question": pa.types.is_string(fields["question"]),
        "answer": pa.types.is_string(fields["answer"]),
        "thought": pa.types.is_string(fields["thought"]),
        "mean_normed_duration_seconds": pa.types.is_float64(
            fields["mean_normed_duration_seconds"]
        ),
        "difficulty": pa.types.is_string(fields["difficulty"]),
    }
    invalid = [name for name, is_valid in valid.items() if not is_valid]
    if invalid:
        observed = {name: str(fields[name]) for name in invalid}
        raise ValueError(f"MMSI-Bench column type mismatch: {observed}")
    return {field.name: str(field.type) for field in schema}


def _choice_letters(question: str) -> list[str]:
    if "Options:" not in question:
        return []
    options = question.split("Options:", 1)[1]
    return re.findall(r"\b([A-D])\s*:", options)


def _answer_letter(value: Any, *, example_id: int) -> str:
    answer = str(value or "").strip()
    if answer not in "ABCD" or len(answer) != 1:
        raise ValueError(f"Invalid MMSI-Bench answer for id {example_id}: {value!r}")
    return answer


def load_examples(
    data_root: Path,
    data_file: Path | None = None,
    *,
    include_images: bool = False,
    include_answers: bool = True,
    strict_release: bool | None = None,
) -> list[dict[str, Any]]:
    """Load and structurally validate rows without exposing thought in results."""

    root = data_root.resolve()
    path = _data_path(root, data_file)
    _validate_schema(path)
    if strict_release is None:
        strict_release = data_file is None
    columns = ["id", "question_type", "question", "difficulty"]
    if include_answers:
        columns.append("answer")
    if include_images:
        columns.append("images")
    examples: list[dict[str, Any]] = []
    for raw in iter_parquet_rows([path], columns, batch_size=32):
        identifier = raw["id"]
        if isinstance(identifier, bool) or not isinstance(identifier, int) or identifier < 0:
            raise ValueError(f"Invalid MMSI-Bench id: {identifier!r}")
        question = str(raw["question"] or "").strip()
        question_type = str(raw["question_type"] or "").strip()
        difficulty = str(raw["difficulty"] or "").strip()
        if not question or not question_type:
            raise ValueError(f"Incomplete MMSI-Bench question metadata for id {identifier}")
        if difficulty not in EXPECTED_DIFFICULTY_COUNTS:
            raise ValueError(
                f"Invalid MMSI-Bench difficulty for id {identifier}: {difficulty!r}"
            )
        if _choice_letters(question) != list("ABCD"):
            raise ValueError(f"MMSI-Bench id {identifier} is not a four-choice question")
        row: dict[str, Any] = {
            "id": identifier,
            "question_type": question_type,
            "question": question,
            "difficulty": difficulty,
        }
        if include_answers:
            row["answer"] = _answer_letter(raw["answer"], example_id=identifier)
        if include_images:
            images = list(raw["images"] or [])
            if not 2 <= len(images) <= 10:
                raise ValueError(
                    f"MMSI-Bench id {identifier} has {len(images)} images; expected 2..10"
                )
            row["images"] = images
        examples.append(row)

    ids = [row["id"] for row in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("MMSI-Bench IDs are not unique")
    if strict_release and (len(examples) != EXPECTED_ROWS or set(ids) != EXPECTED_IDS):
        raise ValueError(
            "MMSI-Bench row/ID inventory differs from the pinned release: "
            f"rows={len(examples)}, id_min={min(ids, default=None)}, id_max={max(ids, default=None)}"
        )
    return examples


def build_prompt(example: dict[str, Any]) -> str:
    return f"{example['question']}\n{DIRECT_PROMPT_SUFFIX}"


def _image_paths(data_root: Path, example: dict[str, Any]) -> list[Path]:
    return [
        materialize_image(data_root, f"{example['id']}_image_{index}", value)
        for index, value in enumerate(example["images"], start=1)
    ]


def build_content(data_root: Path, example: dict[str, Any]) -> list[dict[str, Any]]:
    """Match the official adapter: every image precedes the prompt text."""

    content = [
        {"type": "image_path", "path": path}
        for path in _image_paths(data_root, example)
    ]
    content.append({"type": "text", "text": build_prompt(example)})
    return content


def official_extract_choice(prediction: Any) -> str | None:
    """Reproduce the pinned official regex-only answer extractor."""

    if prediction is None:
        return None
    try:
        text = str(prediction)
    except Exception:
        return None
    double_ticks = re.search(r"``([^`]*)``", text)
    if double_ticks:
        text = double_ticks.group(1)
    single_ticks = re.search(r"`([^`]*)`", text)
    if single_ticks:
        text = single_ticks.group(1)
    match = re.search(r"\b[A-D]\b(?!\s[a-zA-Z])", text)
    return match.group() if match else None


def _prediction_row(example: dict[str, Any], response: Any) -> dict[str, Any]:
    return {
        "id": example["id"],
        "question_type": example["question_type"],
        "difficulty": example["difficulty"],
        "response": str(response).strip(),
    }


def _validated_prediction_index(
    rows: Iterable[Any],
    truth: dict[int, dict[str, Any]],
    *,
    require_exact_fields: bool,
) -> dict[int, dict[str, Any]]:
    indexed: dict[int, dict[str, Any]] = {}
    for position, value in enumerate(rows):
        if not isinstance(value, dict):
            raise ValueError(f"MMSI-Bench prediction row {position} must be an object")
        if require_exact_fields and set(value) != set(PREDICTION_FIELDS):
            raise ValueError(
                f"MMSI-Bench prediction row {position} fields must be {list(PREDICTION_FIELDS)}"
            )
        identifier = value.get("id")
        if isinstance(identifier, bool) or not isinstance(identifier, int):
            raise ValueError(f"Invalid MMSI-Bench prediction id: {identifier!r}")
        if identifier not in truth:
            raise ValueError(f"MMSI-Bench predictions contain unknown id: {identifier}")
        if identifier in indexed:
            raise ValueError(f"MMSI-Bench predictions contain duplicate id: {identifier}")
        if require_exact_fields:
            authoritative = truth[identifier]
            if value["question_type"] != authoritative["question_type"]:
                raise ValueError(f"Resume question_type mismatch for MMSI-Bench id {identifier}")
            if value["difficulty"] != authoritative["difficulty"]:
                raise ValueError(f"Resume difficulty mismatch for MMSI-Bench id {identifier}")
        indexed[identifier] = dict(value)
    return indexed


def run_inference(args: argparse.Namespace) -> None:
    if args.enable_thinking or not args.disable_thinking:
        raise ValueError("The MMSI-Bench protocol requires --disable-thinking")
    if args.temperature != 0.0:
        raise ValueError("The MMSI-Bench protocol requires --temperature 0")
    if args.max_tokens != 2048:
        raise ValueError("The MMSI-Bench protocol requires --max-tokens 2048")
    if args.max_images_per_prompt < 10:
        raise ValueError("MMSI-Bench requires --max-images-per-prompt at least 10")

    root = args.data_root.resolve()
    # Inference never reads either reference-answer or annotated-thought data.
    all_examples = load_examples(
        root, args.data_file, include_images=True, include_answers=False
    )
    examples = select_rows(all_examples, args.start_index, args.max_samples)
    truth = {row["id"]: row for row in examples}
    partial = validate_output_policy(args.output, args.resume, args.overwrite)
    if partial.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(f"Partial output exists; use --resume or --overwrite: {partial}")

    existing_rows: list[dict[str, Any]] = []
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("MMSI-Bench prediction JSON must be an array")
        existing_rows.extend(final)
    if args.resume:
        existing_rows.extend(read_jsonl_tolerant(partial))
    completed = _validated_prediction_index(
        existing_rows, truth, require_exact_fields=True
    )
    pending = [row for row in examples if row["id"] not in completed]
    print(
        f"MMSI-Bench: total={len(examples)} completed={len(completed)} "
        f"pending={len(pending)}"
    )
    if pending:
        generator = VLLMChatGenerator(args)
        for batch in batched(pending, args.batch_size):
            requests = [
                {"prompt": "", "content": build_content(root, row)} for row in batch
            ]
            responses = generator.generate(requests)
            checkpoint = [
                _prediction_row(row, response)
                for row, response in zip(batch, responses, strict=True)
            ]
            append_jsonl(partial, checkpoint)
            completed.update({row["id"]: row for row in checkpoint})

    ordered = [completed[row["id"]] for row in examples]
    if any(FORBIDDEN_PREDICTION_FIELDS & set(row) for row in ordered):
        raise AssertionError("Sensitive MMSI-Bench fields reached prediction output")
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    atomic_write_json(
        Path(str(args.output) + ".run.json"),
        inference_run_metadata(
            args,
            benchmark="MMSI-Bench",
            protocol={
                "dataset_repository": DATASET_REPOSITORY,
                "dataset_revision": DATASET_REVISION,
                "dataset_sha256": DATASET_SHA256,
                "official_repository": OFFICIAL_REPOSITORY,
                "official_evaluator_revision": OFFICIAL_REVISION,
                "selected_count": len(examples),
                "selected_ids": [row["id"] for row in examples],
                "start_index": args.start_index,
                "max_samples": args.max_samples,
                "prompt_suffix": DIRECT_PROMPT_SUFFIX,
                "message_order": "all images in source order, then text",
                "prediction_fields": list(PREDICTION_FIELDS),
                "omitted_sensitive_fields": sorted(FORBIDDEN_PREDICTION_FIELDS),
                "answer_extraction": "pinned official regex-only extractor",
                "primary_metric": "overall exact accuracy",
            },
        ),
    )
    print(f"Saved {len(ordered)} MMSI-Bench predictions to {args.output}")


def calculate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: defaultdict[str, list[bool]] = defaultdict(list)
    by_difficulty: defaultdict[str, list[bool]] = defaultdict(list)
    for row in rows:
        correct = bool(row["correct"])
        by_type[str(row["question_type"])].append(correct)
        by_difficulty[str(row["difficulty"])].append(correct)
    return {
        "overall": metric(bool(row["correct"]) for row in rows),
        "question_type": {
            key: metric(values) for key, values in sorted(by_type.items())
        },
        "difficulty": {
            key: metric(values) for key, values in sorted(by_difficulty.items())
        },
        "extraction_coverage": metric(row["extraction"] is not None for row in rows),
    }


def _official_metadata_matches(
    metadata: dict[str, Any] | None, prediction_ids: set[int]
) -> bool:
    """Return whether a complete prediction sidecar records the canonical profile."""

    if not isinstance(metadata, dict) or metadata.get("benchmark") != "MMSI-Bench":
        return False
    sampling = metadata.get("sampling")
    engine = metadata.get("engine")
    protocol = metadata.get("protocol")
    if not all(isinstance(value, dict) for value in (sampling, engine, protocol)):
        return False
    return bool(
        sampling.get("temperature") == 0.0
        and sampling.get("enable_thinking") is False
        and sampling.get("max_tokens") == 2048
        and engine.get("max_images_per_prompt", 0) >= 10
        and protocol.get("dataset_revision") == DATASET_REVISION
        and protocol.get("dataset_sha256") == DATASET_SHA256
        and protocol.get("official_evaluator_revision") == OFFICIAL_REVISION
        and protocol.get("message_order") == "all images in source order, then text"
        and protocol.get("answer_extraction")
        == "pinned official regex-only extractor"
        and protocol.get("selected_ids") == list(range(EXPECTED_ROWS))
        and prediction_ids == EXPECTED_IDS
    )


def run_scoring(args: argparse.Namespace) -> None:
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("MMSI-Bench predictions must be a non-empty JSON array")
    for path in (args.output, args.metrics):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Score output exists; use --overwrite: {path}")

    metadata = prediction_run_metadata(args.predictions)
    if metadata is not None:
        if metadata.get("benchmark") != "MMSI-Bench":
            raise ValueError("Prediction metadata is not for MMSI-Bench")
        revision = metadata.get("protocol", {}).get("dataset_revision")
        if revision != DATASET_REVISION:
            raise ValueError("MMSI-Bench prediction metadata has a different dataset revision")

    # Ground truth and grouping labels are always reloaded from Parquet. Any
    # answer, thought, image, type, or difficulty fields in predictions are ignored.
    examples = load_examples(args.data_root.resolve(), args.data_file)
    truth = {row["id"]: row for row in examples}
    indexed = _validated_prediction_index(
        predictions, truth, require_exact_fields=False
    )
    complete = len(indexed) == EXPECTED_ROWS and set(indexed) == EXPECTED_IDS
    if not complete and not args.allow_partial:
        missing = sorted(EXPECTED_IDS - set(indexed))
        raise ValueError(
            "MMSI-Bench scoring requires all 1,000 pinned-release predictions; "
            f"found {len(indexed)} and first missing IDs are {missing[:5]}. "
            "Use --allow-partial only for an explicitly selected smoke test."
        )
    scored: list[dict[str, Any]] = []
    for prediction in predictions:
        authoritative = truth[prediction["id"]]
        response = str(prediction.get("response", prediction.get("prediction", ""))).strip()
        extraction = official_extract_choice(response)
        scored.append(
            {
                **_prediction_row(authoritative, response),
                "answer": authoritative["answer"],
                "extraction": extraction,
                "correct": extraction == authoritative["answer"],
            }
        )

    metrics = calculate_metrics(scored)
    metadata_verified = _official_metadata_matches(metadata, set(indexed))
    metrics["evaluation_protocol"] = {
        "benchmark": "MMSI-Bench",
        "primary_metric": "overall exact accuracy",
        "answer_extraction": "pinned official regex-only extractor",
        "requires_llm_judge": False,
        "ground_truth": "authoritatively reloaded from pinned Parquet",
        "official_dataset_complete": complete,
        "run_metadata_verified": metadata_verified,
        "official_comparable": complete and metadata_verified,
        "partial_scoring_explicitly_allowed": bool(args.allow_partial),
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": DATASET_REVISION,
        "dataset_sha256": DATASET_SHA256,
        "official_repository": OFFICIAL_REPOSITORY,
        "official_evaluator_revision": OFFICIAL_REVISION,
    }
    metrics["inference_run"] = metadata
    atomic_write_json(args.output, scored)
    atomic_write_json(args.metrics, metrics)
    overall = metrics["overall"]
    print(
        f"MMSI-Bench accuracy: {overall['accuracy'] * 100:.2f}% "
        f"({overall['correct']}/{overall['total']})"
    )


def _assert_counter(name: str, observed: Counter[Any], expected: dict[Any, int]) -> None:
    if dict(observed) != expected:
        raise ValueError(
            f"MMSI-Bench {name} differs from the pinned release: {dict(observed)}"
        )


def run_validation(args: argparse.Namespace) -> None:
    root = args.data_root.resolve()
    path = _data_path(root, args.data_file)
    schema = _validate_schema(path)
    official_release = args.data_file is None
    size = path.stat().st_size
    if official_release and size != DATASET_FILE_SIZE:
        raise ValueError(
            f"MMSI-Bench size mismatch: expected {DATASET_FILE_SIZE}, got {size}"
        )
    digest = sha256_file(path)
    if official_release and digest != DATASET_SHA256:
        raise ValueError(
            f"MMSI-Bench SHA256 mismatch: expected {DATASET_SHA256}, got {digest}"
        )

    examples = load_examples(
        root, args.data_file, include_images=True, strict_release=official_release
    )
    question_types = Counter(row["question_type"] for row in examples)
    difficulties = Counter(row["difficulty"] for row in examples)
    image_counts = Counter(len(row["images"]) for row in examples)
    unique_images: set[str] = set()
    image_formats: Counter[str] = Counter()
    image_slots = 0
    decoded_bytes = 0
    materialized = 0
    for row in examples:
        for index, value in enumerate(row["images"], start=1):
            image_id = f"{row['id']}_image_{index}"
            raw = embedded_image_bytes(value, example_id=image_id)
            image_extension(raw)
            image_formats[verify_image_bytes(raw, example_id=image_id)] += 1
            unique_images.add(hashlib.sha256(raw).hexdigest())
            image_slots += 1
            decoded_bytes += len(raw)
            if args.materialize_images:
                materialize_image(root, image_id, value)
                materialized += 1

    if official_release:
        _assert_counter(
            "question_type counts", question_types, EXPECTED_QUESTION_TYPE_COUNTS
        )
        _assert_counter("difficulty counts", difficulties, EXPECTED_DIFFICULTY_COUNTS)
        _assert_counter(
            "image count distribution",
            image_counts,
            EXPECTED_IMAGE_COUNT_DISTRIBUTION,
        )
        if image_slots != EXPECTED_IMAGE_SLOTS:
            raise ValueError(
                f"MMSI-Bench image slots mismatch: expected {EXPECTED_IMAGE_SLOTS}, "
                f"got {image_slots}"
            )
        if len(unique_images) != EXPECTED_UNIQUE_DECODED_IMAGES:
            raise ValueError(
                "MMSI-Bench unique decoded-image count mismatch: "
                f"expected {EXPECTED_UNIQUE_DECODED_IMAGES}, got {len(unique_images)}"
            )

    observed_stats = {
        "rows": len(examples),
        "id_min": min((row["id"] for row in examples), default=None),
        "id_max": max((row["id"] for row in examples), default=None),
        "unique_ids": len({row["id"] for row in examples}),
        "complete_questions": sum(bool(row["question"]) for row in examples),
        "complete_answers": sum(bool(row["answer"]) for row in examples),
        "question_type_counts": dict(sorted(question_types.items())),
        "difficulty_counts": dict(sorted(difficulties.items())),
        "image_count_distribution": {
            str(key): value for key, value in sorted(image_counts.items())
        },
        "image_slots": image_slots,
        "unique_images_by_decoded_bytes_sha256": len(unique_images),
        "decoded_image_bytes": decoded_bytes,
        "image_formats": dict(sorted(image_formats.items())),
    }
    manifest = {
        "benchmark": "MMSI-Bench",
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": DATASET_REVISION,
        "data_file": str(path),
        "parquet_size": size,
        "parquet_sha256": digest,
        "official_repository": OFFICIAL_REPOSITORY,
        "official_revision": OFFICIAL_REVISION,
        "schema": schema,
        "difficulty_storage": "string",
        "four_choice_letters": list("ABCD"),
        "primary_metric": "overall exact accuracy",
        "breakdowns": ["question_type", "difficulty"],
        "answer_extraction": "pinned official regex-only extractor; no LLM judge",
        "official_release": official_release,
        "statistics_source": (
            "observed from the pinned Parquet release; these are strict release targets, "
            "not statistics copied from the paper"
        ),
        "pinned_release_observed_stats": observed_stats,
        "release_note": (
            "The pinned Parquet has 1,987 unique images by SHA256 of decoded bytes; "
            "the paper reports 1,990, so validation uses the observed release value."
        ),
        "images_materialized": bool(args.materialize_images),
        "materialized_image_files": materialized,
    }
    atomic_write_json(args.output, manifest)
    print(f"Validated MMSI-Bench and saved manifest to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate MMSI-Bench predictions")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--data-file", type=Path)
    infer.set_defaults(
        func=run_inference,
        enable_thinking=False,
        disable_thinking=True,
        temperature=0.0,
        max_tokens=2048,
        max_model_len=65536,
        max_images_per_prompt=10,
        batch_size=4,
    )

    score = subparsers.add_parser("score", help="Score MMSI-Bench predictions")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument("--data-file", type=Path)
    score.add_argument(
        "--allow-partial",
        action="store_true",
        help="Score an explicit subset; the result is not official-comparable",
    )
    score.add_argument("--overwrite", action="store_true")
    score.set_defaults(func=run_scoring)

    validate = subparsers.add_parser("validate", help="Validate pinned MMSI-Bench data")
    validate.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    validate.add_argument("--data-file", type=Path)
    validate.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    validate.add_argument("--materialize-images", action="store_true")
    validate.set_defaults(func=run_validation)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
