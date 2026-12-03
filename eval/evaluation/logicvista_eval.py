#!/usr/bin/env python3
"""Standalone vLLM inference and exact-set scoring for LogicVista."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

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
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "LogicVista"
OFFICIAL_REPOSITORY = "Yijia-Xiao/LogicVista"
OFFICIAL_REVISION = "e5795f17189ce1243231250af7d8c112ae2c5a57"
PARQUET_REPOSITORY = "lscpku/LogicVista"
PARQUET_REVISION = "6da949acf6ae287b59c98d1a92c8c650dd02550d"
DATA_FILENAME = "test-00000-of-00001.parquet"
DATA_SIZE = 19_696_849
DATA_SHA256 = "a0c089ee34a17827584368b3c7804eea2650e166fd3d9ed1c14b877cce51d484"
EXPECTED_ROWS = 448
EXPECTED_SKILLS = {
    "inductive": 107,
    "deductive": 93,
    "numerical": 95,
    "spatial": 79,
    "mechanical": 74,
}
REQUIRED_COLUMNS = {
    "question",
    "answer",
    "reasoning",
    "skill",
    "broad_capability",
    "specific_capability",
    "imagesource",
    "sourcelink",
    "liscenced",
    "id",
    "image",
}
FINAL_INSTRUCTION = (
    "Reason carefully about the visual puzzle. At the end, output exactly "
    "ANSWER: [LETTER(S)]. For multiple answers, list every choice once in "
    "alphabetical or numeric order, for example ANSWER: [A, C]."
)


def _paths(data_root: Path, data_files: list[Path] | None) -> list[Path]:
    return parquet_paths(data_root, "test-*.parquet", data_files)


def normalize_answer_set(value: Any) -> tuple[str, ...]:
    text = str(value).strip().upper()
    if not text:
        return ()
    tokens = [token.strip().strip("()[]") for token in re.split(r"\s*,\s*", text)]
    if not all(re.fullmatch(r"[A-I]|[1-9]", token) for token in tokens):
        raise ValueError(f"Invalid LogicVista answer set: {value!r}")
    return tuple(sorted(set(tokens)))


def load_examples(
    data_root: Path,
    data_files: list[Path] | None = None,
    *,
    include_images: bool = False,
) -> list[dict[str, Any]]:
    paths = _paths(data_root, data_files)
    missing = REQUIRED_COLUMNS - parquet_columns(paths)
    if missing:
        raise ValueError(f"LogicVista Parquet is missing columns: {sorted(missing)}")
    columns = sorted(REQUIRED_COLUMNS if include_images else REQUIRED_COLUMNS - {"image"})
    examples: list[dict[str, Any]] = []
    for raw in iter_parquet_rows(paths, columns):
        identifier = str(raw["id"]).strip()
        if not identifier:
            raise ValueError("LogicVista row has an empty ID")
        row = {
            "id": identifier,
            "question": str(raw["question"] or "").strip(),
            "answer": normalize_answer_set(raw["answer"] or ""),
            "skill": [str(value) for value in (raw["skill"] or [])],
            "broad_capability": [str(value) for value in (raw["broad_capability"] or [])],
            "specific_capability": [str(value) for value in (raw["specific_capability"] or [])],
            "imagesource": str(raw["imagesource"] or "").strip(),
            "sourcelink": str(raw["sourcelink"] or "").strip(),
            "licensed": str(raw["liscenced"] or "").strip(),
        }
        if include_images:
            row["image"] = raw["image"]
        examples.append(row)
    ids = [row["id"] for row in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("LogicVista IDs are not unique")
    if data_files is None and len(examples) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} LogicVista rows, got {len(examples)}")
    return examples


def build_prompt(example: dict[str, Any]) -> str:
    question = example["question"] or "Select the correct option shown in the image."
    return f"{question}\n{FINAL_INSTRUCTION}"


def resolve_image(data_root: Path, example: dict[str, Any]) -> Path:
    return materialize_image(data_root, example["id"], example.get("image"))


def _prediction_row(example: dict[str, Any], response: str) -> dict[str, Any]:
    return {
        "id": example["id"],
        "question": example["question"],
        "skill": example["skill"],
        "broad_capability": example["broad_capability"],
        "specific_capability": example["specific_capability"],
        "response": str(response).strip(),
    }


def run_inference(args: argparse.Namespace) -> None:
    if args.disable_thinking or not args.enable_thinking:
        raise ValueError("The configured LogicVista protocol requires --enable-thinking")
    root = args.data_root.resolve()
    examples = select_rows(
        load_examples(root, args.data_file, include_images=True),
        args.start_index,
        args.max_samples,
    )
    partial = validate_output_policy(args.output, args.resume, args.overwrite)
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("LogicVista prediction JSON must be an array")
        completed.update({str(row["id"]): row for row in final})
    if args.resume:
        completed.update({str(row["id"]): row for row in read_jsonl_tolerant(partial)})
    selected_ids = {row["id"] for row in examples}
    foreign = set(completed) - selected_ids
    if foreign:
        raise ValueError(f"Resume file contains LogicVista IDs outside this run: {sorted(foreign)[:5]}")
    pending = [row for row in examples if row["id"] not in completed]
    print(f"LogicVista test: total={len(examples)} completed={len(completed)} pending={len(pending)}")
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
            benchmark="LogicVista",
            protocol={
                "split": "test",
                "selected_count": len(examples),
                "start_index": args.start_index,
                "official_revision": OFFICIAL_REVISION,
                "parquet_revision": PARQUET_REVISION,
                "data_sha256": DATA_SHA256,
                "prompt": "reasoning followed by terminal ANSWER: [LETTER(S)]",
                "metric": "order-independent exact choice-set accuracy",
            },
        ),
    )
    print(f"Saved {len(ordered)} predictions to {args.output}")


def extract_answer_set(response: Any) -> tuple[str, ...] | None:
    text = str(response).strip()
    matches = re.findall(r"(?is)\bANSWER\s*:\s*\[([^\]]*)\]", text)
    candidate = matches[-1] if matches else text
    candidate = candidate.strip()
    if not candidate:
        return ()
    if not matches and not re.fullmatch(r"\s*[A-I1-9](?:\s*,\s*[A-I1-9])*\s*", candidate, re.IGNORECASE):
        return None
    try:
        return normalize_answer_set(candidate)
    except ValueError:
        return None


def _multi_group_metrics(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: defaultdict[str, list[bool]] = defaultdict(list)
    for row in rows:
        values = row.get(field) or ["unknown"]
        for value in values:
            groups[str(value)].append(bool(row["correct"]))
    return {name: metric(flags) for name, flags in sorted(groups.items())}


def calculate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "overall": metric(bool(row["correct"]) for row in rows),
        "skill": _multi_group_metrics(rows, "skill"),
        "broad_capability": _multi_group_metrics(rows, "broad_capability"),
        "specific_capability": _multi_group_metrics(rows, "specific_capability"),
        "extraction_coverage": metric(row["extraction"] is not None for row in rows),
    }


def run_scoring(args: argparse.Namespace) -> None:
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("LogicVista predictions must be a non-empty JSON array")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Score output exists; use --overwrite: {args.output}")
    metadata = prediction_run_metadata(args.predictions)
    if metadata is not None and metadata.get("benchmark") != "LogicVista":
        raise ValueError("Prediction metadata is not for LogicVista")
    examples = load_examples(args.data_root.resolve(), args.data_file)
    truth = {row["id"]: row for row in examples}
    ids = [str(row.get("id")) for row in predictions]
    if len(ids) != len(set(ids)):
        raise ValueError("LogicVista predictions contain duplicate IDs")
    unknown = set(ids) - set(truth)
    if unknown:
        raise ValueError(f"LogicVista predictions contain unknown IDs: {sorted(unknown)[:5]}")
    scored: list[dict[str, Any]] = []
    for prediction in predictions:
        example = truth[str(prediction["id"])]
        response = str(prediction.get("response", prediction.get("prediction", ""))).strip()
        row = _prediction_row(example, response)
        extraction = extract_answer_set(response)
        row["answer"] = list(example["answer"])
        row["extraction"] = list(extraction) if extraction is not None else None
        row["correct"] = extraction == example["answer"]
        scored.append(row)
    atomic_write_json(args.output, scored)
    metrics = calculate_metrics(scored)
    complete = len(scored) == EXPECTED_ROWS and set(ids) == set(truth)
    metrics["evaluation_protocol"] = {
        "benchmark": "LogicVista",
        "metric": "order-independent exact choice-set accuracy",
        "official_dataset_complete": complete,
        "official_comparable": False,
        "local_protocol_comparable": complete,
        "requires_llm_judge": False,
        "official_revision": OFFICIAL_REVISION,
        "parquet_revision": PARQUET_REVISION,
        "parser_note": "deterministic terminal-answer parser replaces the upstream GPT-4 extraction step",
    }
    metrics["inference_run"] = metadata
    atomic_write_json(args.metrics, metrics)
    overall = metrics["overall"]
    print(f"LogicVista accuracy: {overall['accuracy'] * 100:.2f}% ({overall['correct']}/{overall['total']})")


def run_validation(args: argparse.Namespace) -> None:
    root = args.data_root.resolve()
    paths = _paths(root, args.data_file)
    path = paths[0]
    if args.data_file is None:
        if len(paths) != 1 or path.stat().st_size != DATA_SIZE or sha256_file(path) != DATA_SHA256:
            raise ValueError("LogicVista Parquet does not match the pinned release")
    examples = load_examples(root, args.data_file, include_images=True)
    formats: Counter[str] = Counter()
    total_bytes = 0
    for row in examples:
        raw = embedded_image_bytes(row["image"], example_id=row["id"])
        total_bytes += len(raw)
        image_extension(raw)
        formats[verify_image_bytes(raw, example_id=row["id"])] += 1
        if args.materialize_images:
            materialize_image(root, row["id"], row["image"])
    skill_counts = Counter(value for row in examples for value in row["skill"])
    if args.data_file is None and dict(skill_counts) != EXPECTED_SKILLS:
        raise ValueError(f"LogicVista skill counts differ from the official release: {dict(skill_counts)}")
    manifest = {
        "benchmark": "LogicVista",
        "official_repository": OFFICIAL_REPOSITORY,
        "official_revision": OFFICIAL_REVISION,
        "parquet_repository": PARQUET_REPOSITORY,
        "parquet_revision": PARQUET_REVISION,
        "rows": len(examples),
        "file": {
            "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        },
        "skill_counts": dict(sorted(skill_counts.items())),
        "answer_counts": dict(sorted(Counter(", ".join(row["answer"]) for row in examples).items())),
        "empty_question_and_answer_rows": sum(not row["question"] and not row["answer"] for row in examples),
        "image_formats": dict(sorted(formats.items())),
        "decoded_image_bytes": total_bytes,
        "images_materialized": args.materialize_images,
        "metric": "order-independent exact choice-set accuracy",
        "license": "Apache-2.0",
    }
    atomic_write_json(args.output, manifest)
    print(f"Validated {len(examples)} LogicVista rows and saved {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    infer = subparsers.add_parser("infer", help="Generate LogicVista predictions")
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
        max_model_len=65536,
        batch_size=16,
        max_images_per_prompt=1,
    )
    score = subparsers.add_parser("score", help="Score LogicVista predictions")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument("--data-file", type=Path, action="append")
    score.add_argument("--overwrite", action="store_true")
    score.set_defaults(func=run_scoring)
    validate = subparsers.add_parser("validate", help="Validate pinned LogicVista data")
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
