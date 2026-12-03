#!/usr/bin/env python3
"""We-Math testmini inference and pinned official-compatible scoring.

The public leaderboard split has 1,740 rows arranged into 525 compositional
groups.  Besides ordinary multiple-choice accuracy, this module reproduces the
strict and loose IK/IG/CM/RM metrics from the pinned We-Math evaluator.

Upstream references:
  - Dataset: https://huggingface.co/datasets/We-Math/We-Math
  - Evaluator: https://github.com/We-Math/We-Math
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq
from PIL import Image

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


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "We-Math"
DATASET_ID = "We-Math/We-Math"
DATASET_REVISION = "527c44d4d94c4e3c7c98157460146a8b18c8420a"
EVALUATOR_REVISION = "b36365b878d5a7bb116b8bb74d5c35d3f3cdfd09"
DATA_FILENAME = "testmini-00000-of-00001-adbfe22dcd3558e6.parquet"
DATA_URL = (
    "https://hf-mirror.com/datasets/We-Math/We-Math/resolve/"
    f"{DATASET_REVISION}/data/{DATA_FILENAME}?download=true"
)
EXPECTED_SIZE = 23_075_805
EXPECTED_SHA256 = "bb16b217ec8ca2f4cd8aa5f1fb041896d9a5341735e0ae9be236982ccd0b2a4b"
EXPECTED_ROWS = 1_740
EXPECTED_GROUPS = 525
EXPECTED_KEY_COUNTS = {
    "2steps_1": 360,
    "2steps_2": 360,
    "2steps_multi": 360,
    "3steps_1": 165,
    "3steps_2": 165,
    "3steps_3": 165,
    "3steps_multi": 165,
}
REQUIRED_COLUMNS = {
    "ID",
    "split",
    "knowledge concept",
    "question",
    "option",
    "answer",
    "image_path",
    "key",
    "question number",
    "knowledge concept description",
}

OFFICIAL_PROMPT_PREFIX = (
    "Now, we require you to solve a multiple-choice math question. "
    "Please briefly describe your thought process and provide the final answer(option)."
)
OFFICIAL_FORMAT_INSTRUCTION = (
    "Regarding the format, please answer following the template below, and be "
    "sure to include two <> symbols:\n"
    "<Thought process>: <<your thought process>> <Answer>: <<your option>>"
)


def data_path(data_root: Path, data_file: Path | None = None) -> Path:
    path = data_file.resolve() if data_file else data_root / "data" / DATA_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"We-Math testmini Parquet does not exist: {path}. "
            f"Run {data_root / 'download_data.sh'} first."
        )
    return path


def normalize_group_id(raw_group_id: str) -> str:
    """Normalize the published ``3stpes_*`` typo without changing source data."""
    if raw_group_id.startswith("3stpes_"):
        return "3steps_" + raw_group_id.removeprefix("3stpes_")
    return raw_group_id


def _normalized_row(row: dict[str, Any]) -> dict[str, Any]:
    raw_group_id = str(row["ID"])
    return {
        "id": raw_group_id,
        "group_id": normalize_group_id(raw_group_id),
        "split": str(row["split"]),
        "knowledge_concept": str(row["knowledge concept"]),
        "question": str(row["question"]),
        "option": str(row["option"]),
        "answer": str(row["answer"]).strip().upper(),
        "image_path": row.get("image_path"),
        "key": str(row["key"]),
        "question_number": int(row["question number"]),
        "knowledge_concept_description": str(
            row["knowledge concept description"]
        ),
    }


def _expected_group_keys(group_id: str) -> set[str]:
    if group_id.startswith("2steps_"):
        return {"2steps_1", "2steps_2", "2steps_multi"}
    if group_id.startswith("3steps_"):
        return {"3steps_1", "3steps_2", "3steps_3", "3steps_multi"}
    raise ValueError(f"Invalid We-Math group id: {group_id}")


def _validate_example_shape(examples: list[dict[str, Any]], *, complete: bool) -> None:
    question_numbers = [row["question_number"] for row in examples]
    if len(question_numbers) != len(set(question_numbers)):
        raise ValueError("We-Math question numbers are not unique")

    groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in examples:
        if row["split"] != "testmini":
            raise ValueError(
                f"Unexpected We-Math split for question {row['question_number']}: "
                f"{row['split']!r}"
            )
        if row["answer"] not in set("ABCDEFGH"):
            raise ValueError(
                f"Invalid answer for We-Math question {row['question_number']}: "
                f"{row['answer']!r}"
            )
        groups[row["group_id"]].append(row)

    for group_id, rows in groups.items():
        keys = [row["key"] for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate keys in We-Math group {group_id}: {keys}")
        if complete and set(keys) != _expected_group_keys(group_id):
            raise ValueError(
                f"Unexpected We-Math group shape for {group_id}: {sorted(keys)}"
            )

    if complete:
        counts = Counter(row["key"] for row in examples)
        if len(examples) != EXPECTED_ROWS or len(groups) != EXPECTED_GROUPS:
            raise ValueError(
                f"Expected {EXPECTED_ROWS} rows/{EXPECTED_GROUPS} groups, got "
                f"{len(examples)} rows/{len(groups)} groups"
            )
        if dict(counts) != EXPECTED_KEY_COUNTS:
            raise ValueError(f"Unexpected We-Math key counts: {dict(counts)}")
        if set(question_numbers) != set(range(1, EXPECTED_ROWS + 1)):
            raise ValueError("We-Math question numbers must be exactly 1..1740")


def load_examples(
    data_root: Path, data_file: Path | None = None, *, include_images: bool = True
) -> list[dict[str, Any]]:
    path = data_path(data_root, data_file)
    schema_names = set(pq.read_schema(path).names)
    missing = REQUIRED_COLUMNS - schema_names
    if missing:
        raise ValueError(f"We-Math Parquet is missing columns: {sorted(missing)}")
    columns = None if include_images else [
        name for name in pq.read_schema(path).names if name != "image_path"
    ]
    examples = [_normalized_row(row) for row in pq.read_table(path, columns=columns).to_pylist()]
    _validate_example_shape(examples, complete=True)
    return examples


def build_prompt(example: dict[str, Any]) -> str:
    return (
        f"{OFFICIAL_PROMPT_PREFIX}\n"
        f"Question: {str(example['question']).strip()}\n"
        f"Option: {str(example['option']).strip()}\n"
        f"{OFFICIAL_FORMAT_INSTRUCTION}"
    )


def _image_extension(raw: bytes) -> str:
    if raw.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return ".webp"
    raise ValueError("Unsupported image encoding in We-Math Parquet")


def image_bytes(example: dict[str, Any]) -> bytes:
    payload = example.get("image_path")
    raw = payload.get("bytes") if isinstance(payload, dict) else None
    if not raw:
        raise ValueError(
            f"We-Math question {example['question_number']} has no embedded image bytes"
        )
    return raw


def resolve_image(data_root: Path, example: dict[str, Any]) -> Path:
    raw = image_bytes(example)
    image_dir = data_root / "images"
    path = image_dir / f"{int(example['question_number']):04d}{_image_extension(raw)}"
    if not path.exists():
        image_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    elif path.read_bytes() != raw:
        raise ValueError(f"Materialized We-Math image differs from question data: {path}")
    return path


def _select_examples(
    examples: list[dict[str, Any]], start: int, maximum: int
) -> list[dict[str, Any]]:
    if start < 0:
        raise ValueError("--start-index must be non-negative")
    selected = examples[start:]
    return selected[:maximum] if maximum > 0 else selected


def _prediction_row(example: dict[str, Any], response: str) -> dict[str, Any]:
    row = {key: value for key, value in example.items() if key != "image_path"}
    # Keep the published aliases so output remains consumable by the upstream
    # pandas-based evaluator in addition to this normalized local scorer.
    row.update(
        {
            "ID": example["id"],
            "knowledge concept": example["knowledge_concept"],
            "question number": example["question_number"],
            "knowledge concept description": example["knowledge_concept_description"],
        }
    )
    row["response"] = response
    return row


def run_inference(args: argparse.Namespace) -> None:
    if args.disable_thinking:
        raise ValueError("The We-Math runner requires thinking mode")
    data_root = args.data_root.resolve()
    all_examples = load_examples(data_root, args.data_file, include_images=True)
    examples = _select_examples(all_examples, args.start_index, args.max_samples)
    partial = validate_output_policy(args.output, args.resume, args.overwrite)

    completed: dict[int, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("We-Math prediction JSON must be an array")
        completed.update({int(row["question_number"]): row for row in final})
    if args.resume:
        completed.update(
            {int(row["question_number"]): row for row in read_jsonl_tolerant(partial)}
        )

    selected_ids = {row["question_number"] for row in examples}
    foreign = set(completed) - selected_ids
    if foreign:
        raise ValueError(
            f"Resume file contains question numbers outside this run: {sorted(foreign)[:5]}"
        )
    pending = [row for row in examples if row["question_number"] not in completed]
    print(
        f"We-Math testmini: total={len(examples)} completed={len(completed)} "
        f"pending={len(pending)}"
    )

    if pending:
        generator = VLLMChatGenerator(args)
        for batch in batched(pending, args.batch_size):
            requests = [
                {
                    "prompt": build_prompt(example),
                    "image_path": resolve_image(data_root, example),
                }
                for example in batch
            ]
            responses = generator.generate(requests)
            rows = [
                _prediction_row(example, response)
                for example, response in zip(batch, responses, strict=True)
            ]
            completed.update({int(row["question_number"]): row for row in rows})
            append_jsonl(partial, rows)

    ordered = [completed[row["question_number"]] for row in examples]
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    metadata = inference_run_metadata(
        args,
        benchmark="We-Math",
        protocol={
            "split": "testmini",
            "prompt": "pinned official We-Math zero-shot prompt",
            "selected_count": len(examples),
            "start_index": args.start_index,
            "data_file": str(data_path(data_root, args.data_file).resolve()),
            "data_revision": DATASET_REVISION,
            "evaluator_revision": EVALUATOR_REVISION,
        },
    )
    atomic_write_json(Path(str(args.output) + ".run.json"), metadata)
    print(f"Saved {len(ordered)} predictions to {args.output}")


def official_extract(response: Any) -> str | None:
    """Port the pinned evaluator's post-``Answer`` A-H extraction."""
    answer_segment = str(response).split("Answer")[-1].strip()
    answer_segment = re.sub(r"[>><<:.]", "", answer_segment).strip()
    return answer_segment[0] if answer_segment and answer_segment[0] in "ABCDEFGH" else None


def robust_extract(response: Any) -> str | None:
    """Diagnostic parser; metrics produced with it are not official-comparable."""
    text = str(response)
    matches = re.findall(
        r"(?i)(?:final\s+answer|answer|option|choice|答案|选项)"
        r"\s*(?:is|:|：|为|是)?\s*[<({\[]*([A-H])(?=[>)}\].,;：:]|\s|$)",
        text,
    )
    if matches:
        return matches[-1].upper()
    single = re.fullmatch(r"\s*[<({\[]*([A-H])[>)}\].,;：:]*\s*", text, re.I)
    return single.group(1).upper() if single else None


def _metric(flags: Iterable[bool]) -> dict[str, Any]:
    values = list(flags)
    correct = sum(values)
    return {
        "accuracy": correct / len(values) if values else None,
        "correct": correct,
        "total": len(values),
    }


def calculate_accuracy_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "overall": _metric(bool(row["correct"]) for row in results),
        "one_step": _metric(
            bool(row["correct"]) for row in results if not row["key"].endswith("_multi")
        ),
        "two_step_multi": _metric(
            bool(row["correct"]) for row in results if row["key"] == "2steps_multi"
        ),
        "three_step_multi": _metric(
            bool(row["correct"]) for row in results if row["key"] == "3steps_multi"
        ),
    }
    for field in ("key", "knowledge_concept"):
        groups: defaultdict[str, list[bool]] = defaultdict(list)
        for row in results:
            groups[str(row[field])].append(bool(row["correct"]))
        metrics[field] = {name: _metric(flags) for name, flags in sorted(groups.items())}
    metrics["extraction"] = dict(
        sorted(Counter("parsed" if row["extraction"] else "unparsed" for row in results).items())
    )
    return metrics


def _dimension_block(
    counts: Counter[str],
    total: int,
    *,
    score_denominator: int,
    rm_name: str,
) -> dict[str, Any]:
    labels = ("IK", "IG", "CM", "RM")
    normalized = {label: counts[label] for label in labels}
    correct_multi = counts["CM"] + counts["RM"]
    eligible_score = (
        (
            total
            - 0.5 * counts["IG"]
            - counts["RM"]
            - counts["IK"]
        )
        / total
        if total
        else None
    )
    # The upstream leaderboard formula fixes the denominator to all 525 groups.
    # Do not emit a deceptively high official score for subset/smoke runs.
    score = eligible_score if total == score_denominator else None
    return {
        "counts": normalized,
        "rates": {
            "IK": counts["IK"] / total if total else None,
            "IG": counts["IG"] / total if total else None,
            "CM": counts["CM"] / total if total else None,
            # The pinned evaluator defines RM rate conditionally among groups
            # whose composite/multi-step question was answered correctly.
            "RM": counts["RM"] / correct_multi if correct_multi else None,
        },
        "rate_denominators": {
            "IK": total,
            "IG": total,
            "CM": total,
            "RM": correct_multi,
        },
        "score": score,
        "score_denominator": score_denominator,
        "eligible_group_diagnostic_score": eligible_score,
        "rote_memorization_definition": rm_name,
    }


def calculate_four_dimensional_metrics(
    results: list[dict[str, Any]], *, score_denominator: int = EXPECTED_GROUPS
) -> dict[str, Any]:
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        grouped[str(row["group_id"])].append(row)

    strict_counts: Counter[str] = Counter()
    loose_counts: Counter[str] = Counter()
    classifications: dict[str, dict[str, str]] = {}
    incomplete: list[str] = []
    for group_id, rows in sorted(grouped.items()):
        by_key = {str(row["key"]): row for row in rows}
        expected = _expected_group_keys(group_id)
        if set(by_key) != expected:
            incomplete.append(group_id)
            continue
        multi_key = next(key for key in expected if key.endswith("_multi"))
        sub_correct = [
            bool(by_key[key]["correct"])
            for key in sorted(expected)
            if key != multi_key
        ]
        multi_correct = bool(by_key[multi_key]["correct"])
        if not multi_correct:
            strict_label = loose_label = "IG" if all(sub_correct) else "IK"
        else:
            strict_label = "CM" if all(sub_correct) else "RM"
            loose_label = "RM" if not any(sub_correct) else "CM"
        strict_counts[strict_label] += 1
        loose_counts[loose_label] += 1
        classifications[group_id] = {"strict": strict_label, "loose": loose_label}

    total = len(classifications)
    strict_counts = Counter({label: strict_counts[label] for label in ("IK", "IG", "CM", "RM")})
    loose_counts = Counter({label: loose_counts[label] for label in ("IK", "IG", "CM", "RM")})
    return {
        "eligible_groups": total,
        "expected_groups": EXPECTED_GROUPS,
        "missing_or_incomplete_group_count": EXPECTED_GROUPS - total,
        "incomplete_groups": incomplete,
        "strict": _dimension_block(
            strict_counts,
            total,
            score_denominator=score_denominator,
            rm_name="at least one subproblem wrong and multi correct",
        ),
        "loose": _dimension_block(
            loose_counts,
            total,
            score_denominator=score_denominator,
            rm_name="all subproblems wrong and multi correct",
        ),
        "classification_by_group": classifications,
    }


def run_scoring(args: argparse.Namespace) -> None:
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("We-Math predictions must be a non-empty JSON array")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Score output exists; use --overwrite: {args.output}")

    metadata = prediction_run_metadata(args.predictions)
    if metadata is not None and metadata.get("benchmark") != "We-Math":
        raise ValueError(
            f"Prediction metadata benchmark is {metadata.get('benchmark')!r}, not 'We-Math'"
        )
    examples = load_examples(args.data_root.resolve(), args.data_file, include_images=False)
    ground_truth = {row["question_number"]: row for row in examples}
    prediction_ids = [int(row.get("question_number")) for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("We-Math predictions contain duplicate question numbers")
    unknown = set(prediction_ids) - set(ground_truth)
    if unknown:
        raise ValueError(f"We-Math predictions contain unknown questions: {sorted(unknown)[:5]}")

    extractor = official_extract if args.parse_mode == "official" else robust_extract
    scored: list[dict[str, Any]] = []
    for original in predictions:
        example = ground_truth[int(original["question_number"])]
        row = _prediction_row(example, str(original.get("response", original.get("prediction", ""))))
        row["extraction"] = extractor(row["response"])
        row["correct"] = row["extraction"] == row["answer"]
        scored.append(row)

    atomic_write_json(args.output, scored)
    accuracy = calculate_accuracy_metrics(scored)
    four_dimensional = calculate_four_dimensional_metrics(scored)
    complete = (
        len(scored) == EXPECTED_ROWS
        and set(prediction_ids) == set(ground_truth)
        and four_dimensional["eligible_groups"] == EXPECTED_GROUPS
    )
    metrics = {
        "accuracy": accuracy,
        "four_dimensional": four_dimensional,
        "evaluation_protocol": {
            "benchmark": "We-Math",
            "split": "testmini",
            "parse_mode": args.parse_mode,
            "official_comparable": complete and args.parse_mode == "official",
            "official_dataset_complete": complete,
            "requires_llm_judge": False,
            "data_revision": DATASET_REVISION,
            "evaluator_revision": EVALUATOR_REVISION,
        },
        "inference_run": metadata,
    }
    atomic_write_json(args.metrics, metrics)
    overall = accuracy["overall"]
    print(
        f"We-Math accuracy: {overall['accuracy'] * 100:.2f}% "
        f"({overall['correct']}/{overall['total']})"
    )
    for mode in ("strict", "loose"):
        score = four_dimensional[mode]["score"]
        if score is not None:
            print(f"We-Math {mode} score: {score * 100:.2f}%")
    if args.parse_mode != "official":
        print("Note: robust parsing is diagnostic and not pinned-evaluator equivalent.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_validation(args: argparse.Namespace) -> None:
    root = args.data_root.resolve()
    path = data_path(root, args.data_file)
    size = path.stat().st_size
    if size != EXPECTED_SIZE:
        raise ValueError(f"We-Math size mismatch: expected {EXPECTED_SIZE}, got {size}")
    checksum = _sha256(path) if args.verify_sha256 else EXPECTED_SHA256
    if checksum != EXPECTED_SHA256:
        raise ValueError(
            f"We-Math SHA-256 mismatch: expected {EXPECTED_SHA256}, got {checksum}"
        )
    examples = load_examples(root, args.data_file, include_images=True)

    image_formats: Counter[str] = Counter()
    image_bytes_total = 0
    if args.verify_images:
        for row in examples:
            raw = image_bytes(row)
            image_bytes_total += len(raw)
            with Image.open(io.BytesIO(raw)) as image:
                image_formats[str(image.format)] += 1
                image.verify()
    else:
        image_bytes_total = sum(len(image_bytes(row)) for row in examples)

    manifest = {
        "benchmark": "We-Math",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "source_url": DATA_URL,
        "license": "CC BY-NC 4.0",
        "evaluator_repository": "We-Math/We-Math",
        "evaluator_revision": EVALUATOR_REVISION,
        "split": "testmini",
        "rows": len(examples),
        "groups": len({row["group_id"] for row in examples}),
        "key_counts": dict(sorted(Counter(row["key"] for row in examples).items())),
        "answer_counts": dict(sorted(Counter(row["answer"] for row in examples).items())),
        "knowledge_concept_count": len({row["knowledge_concept"] for row in examples}),
        "embedded_images": len(examples),
        "embedded_image_bytes": image_bytes_total,
        "image_formats": dict(sorted(image_formats.items())),
        "source_id_typo_preserved": "3stpes_* is normalized only in derived group_id",
        "file": {
            "path": str(path.relative_to(root)),
            "size": size,
            "sha256": checksum,
        },
        "validation": {
            "sha256_verified": args.verify_sha256,
            "all_images_verified_with_pillow": args.verify_images,
        },
        "scope_note": (
            "The paper describes 6,524 original problems; the public leaderboard "
            "testmini evaluation table contains 1,740 rows in 525 groups."
        ),
    }
    atomic_write_json(args.output, manifest)
    print(f"Validated {len(examples)} We-Math rows and saved {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate We-Math predictions with vLLM")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--data-file", type=Path)
    infer.set_defaults(
        func=run_inference,
        enable_thinking=True,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        max_tokens=32768,
        max_model_len=131072,
        max_images_per_prompt=1,
    )

    score = subparsers.add_parser("score", help="Score We-Math predictions")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument("--data-file", type=Path)
    score.add_argument("--parse-mode", choices=("official", "robust"), default="official")
    score.add_argument("--overwrite", action="store_true")
    score.set_defaults(func=run_scoring)

    validate = subparsers.add_parser("validate", help="Validate pinned We-Math data")
    validate.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    validate.add_argument("--data-file", type=Path)
    validate.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "manifest.json")
    validate.add_argument("--verify-sha256", action="store_true")
    validate.add_argument("--verify-images", action="store_true")
    validate.set_defaults(func=run_validation)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
