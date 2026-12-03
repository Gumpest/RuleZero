#!/usr/bin/env python3
"""Independent vLLM inference and official-style scoring for MathVerse.

Official-comparable scoring uses MathVerse's two LLM-judge stages: answer
extraction followed by semantic consistency judgement.  The optional ``strict``
mode is an inexpensive deterministic diagnostic and is not leaderboard-equivalent.

Upstream reference: https://github.com/ZrrSkywalker/MathVerse
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from eval_common import (
    JudgeClient,
    VLLMChatGenerator,
    add_judge_arguments,
    add_vllm_arguments,
    append_jsonl,
    atomic_write_json,
    batched,
    inference_run_metadata,
    judge_metadata,
    prediction_run_metadata,
    read_json,
    read_jsonl_tolerant,
    validate_output_policy,
)
from mathverse_prompts import EXTRACTION_PROMPT, SCORE_PROMPT


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "MathVerse"
MATHVERSE_DATA_REVISION = "3bc86196678bad115a923d2851c6821dbe235939"
MATHVERSE_EVALUATOR_REVISION = "937b090597aeafb8e82b35d310a4bc5b9e2ea29d"


def data_file_for_variant(data_root: Path, variant: str) -> Path:
    name = "testmini_text_only.json" if variant == "text_only" else "testmini.json"
    path = data_root / name
    if not path.is_file():
        raise FileNotFoundError(f"MathVerse data file does not exist: {path}")
    return path


def load_examples(data_root: Path, variant: str, data_file: Path | None = None) -> list[dict[str, Any]]:
    path = data_file.resolve() if data_file else data_file_for_variant(data_root, variant)
    examples = read_json(path)
    if not isinstance(examples, list):
        raise ValueError(f"MathVerse data must be a JSON array: {path}")
    seen: set[str] = set()
    for example in examples:
        sample_index = str(example["sample_index"])
        if sample_index in seen:
            raise ValueError(f"Duplicate MathVerse sample_index: {sample_index}")
        seen.add(sample_index)
        example["sample_index"] = sample_index
    return examples


def resolve_image(data_root: Path, example: dict[str, Any], variant: str) -> Path | None:
    image = str(example.get("image", "")).strip()
    if variant == "text_only" or not image:
        return None
    relative = Path(image)
    candidates = [data_root / relative, data_root / "images" / relative]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Image for sample_index={example['sample_index']} not found; tried {candidates}"
    )


def _select_examples(examples: list[dict[str, Any]], start: int, maximum: int) -> list[dict[str, Any]]:
    if start < 0:
        raise ValueError("--start-index must be non-negative")
    selected = examples[start:]
    if maximum > 0:
        selected = selected[:maximum]
    return selected


def run_inference(args: argparse.Namespace) -> None:
    data_root = args.data_root.resolve()
    examples = _select_examples(
        load_examples(data_root, args.variant, args.data_file),
        args.start_index,
        args.max_samples,
    )
    partial = validate_output_policy(args.output, args.resume, args.overwrite)

    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("MathVerse prediction JSON must be an array")
        completed.update({str(row["sample_index"]): row for row in final})
    if args.resume:
        for row in read_jsonl_tolerant(partial):
            completed[str(row["sample_index"])] = row

    valid = {example["sample_index"] for example in examples}
    foreign = set(completed) - valid
    if foreign:
        raise ValueError(
            f"Resume file contains sample indices outside this selected run: {sorted(foreign)[:5]}"
        )

    pending = [example for example in examples if example["sample_index"] not in completed]
    print(
        f"MathVerse {args.variant}: total={len(examples)} "
        f"completed={len(completed)} pending={len(pending)}"
    )
    prompt_field = "query_cot" if args.prompt_style == "cot" else "query_wo"
    if pending:
        generator = VLLMChatGenerator(args)
        for batch in batched(pending, args.batch_size):
            requests = [
                {
                    "prompt": example[prompt_field],
                    "image_path": resolve_image(data_root, example, args.variant),
                }
                for example in batch
            ]
            responses = generator.generate(requests)
            checkpoint_rows: list[dict[str, Any]] = []
            for example, response in zip(batch, responses, strict=True):
                result = dict(example)
                result["model_answer"] = response
                completed[example["sample_index"]] = result
                checkpoint_rows.append(result)
            append_jsonl(partial, checkpoint_rows)

    ordered = [completed[example["sample_index"]] for example in examples]
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    metadata = inference_run_metadata(
        args,
        benchmark="MathVerse",
        protocol={
            "variant": args.variant,
            "prompt_field": prompt_field,
            "data_file": str((args.data_file or data_file_for_variant(data_root, args.variant)).resolve()),
            "data_revision": MATHVERSE_DATA_REVISION,
            "evaluator_revision": MATHVERSE_EVALUATOR_REVISION,
            "selected_count": len(examples),
            "start_index": args.start_index,
        },
    )
    atomic_write_json(Path(str(args.output) + ".run.json"), metadata)
    print(f"Saved {len(ordered)} predictions to {args.output}")


def truncate_response(response: str, last_words: int) -> str:
    if last_words <= 0:
        return response
    return " ".join(response.split()[-last_words:])


def create_extraction_prompt(response: str) -> str:
    return f"{EXTRACTION_PROMPT.strip()}\n\nModel response: '{response}'\nExtracted Answer: "


def create_score_prompt(example: dict[str, Any], extraction: str) -> str:
    question = example.get("question_for_eval") or example.get("question", "")
    return SCORE_PROMPT.strip().format(
        question=question,
        gt=example.get("answer", ""),
        extraction=extraction,
    )


def clean_extraction(text: str) -> str:
    return re.sub(r"^Extracted [Aa]nswer:\s*", "", text.strip()).strip()


def strict_extract(response: str) -> str:
    """Conservative local extraction for diagnostics, not official scoring."""
    response = response.strip()
    if not response:
        return ""
    boxed = re.findall(r"\\boxed\s*\{([^{}]+)\}", response)
    if boxed:
        return boxed[-1].strip()
    final = re.findall(
        r"(?im)(?:final answer|answer)\s*(?:is|:)\s*([^\n]+)",
        response,
    )
    candidate = final[-1] if final else response.splitlines()[-1]
    candidate = candidate.strip().strip("'\"`$").rstrip(".").strip()
    option = re.fullmatch(r"\(?([A-E])\)?(?:[.:].*)?", candidate, flags=re.IGNORECASE)
    return option.group(1).upper() if option else candidate


def parse_judgement(text: str) -> int | None:
    cleaned = re.sub(r"(?i)judg(?:e)?ment\s*:\s*", "", text).strip()
    match = re.fullmatch(r"([01])", cleaned)
    return int(match.group(1)) if match else None


def judge_consistency(
    judge: JudgeClient,
    example: dict[str, Any],
    extraction: str,
    format_retries: int,
) -> int:
    last = ""
    for _ in range(format_retries + 1):
        last = judge.complete(create_score_prompt(example, extraction))
        parsed = parse_judgement(last)
        if parsed is not None:
            return parsed
    raise ValueError(
        f"Judge did not return 0 or 1 for sample_index={example.get('sample_index')}: {last!r}"
    )


def _metric(flags: Iterable[int]) -> dict[str, Any]:
    values = list(flags)
    correct = sum(values)
    return {
        "accuracy": correct / len(values) if values else None,
        "correct": correct,
        "total": len(values),
    }


def calculate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {"overall": _metric(row["judgement"] for row in results)}
    group_fields = ["subject", "subfield", "problem_version", "source", "question_type"]
    for field in group_fields:
        groups: defaultdict[str, list[int]] = defaultdict(list)
        for row in results:
            value = row.get(field)
            if value is None:
                value = row.get("metadata", {}).get(field)
            if value is None:
                value = row.get("category", {}).get(field)
            if value is not None:
                groups[str(value)].append(int(row["judgement"]))
        metrics[field] = {name: _metric(values) for name, values in sorted(groups.items())}

    subject_subfield: defaultdict[str, defaultdict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in results:
        metadata = row.get("metadata", {})
        category = row.get("category", {})
        subject = row.get("subject") or metadata.get("subject") or category.get("subject")
        subfield = row.get("subfield") or metadata.get("subfield") or category.get("subfield")
        if subject is not None and subfield is not None:
            subject_subfield[str(subject)][str(subfield)].append(int(row["judgement"]))
    metrics["subject_subfield"] = {
        subject: {name: _metric(values) for name, values in sorted(subfields.items())}
        for subject, subfields in sorted(subject_subfield.items())
    }
    return metrics


def run_scoring(args: argparse.Namespace) -> None:
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("MathVerse predictions must be a non-empty JSON array")

    judge = JudgeClient(args) if args.scoring_mode == "official_judge" else None
    scored: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        existing = read_json(args.output)
        if not isinstance(existing, list):
            raise ValueError("Existing MathVerse score output must be a JSON array")
        scored = {str(row["sample_index"]): row for row in existing}
    elif args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Score output exists; use --resume or --overwrite: {args.output}")

    for index, original in enumerate(predictions, 1):
        sample_index = str(original["sample_index"])
        if args.resume and sample_index in scored and "judgement" in scored[sample_index]:
            continue
        example = dict(original)
        answer = example.get("answer")
        if answer is None or str(answer) == "":
            raise ValueError("MathVerse prediction has no public answer and cannot be scored")
        response = truncate_response(str(example.get("model_answer", "")), args.trunk_response)
        if judge is None:
            extraction = strict_extract(response)
            judgement = int(extraction.strip() == str(answer).strip())
        else:
            extraction = clean_extraction(judge.complete(create_extraction_prompt(response)))
            judgement = judge_consistency(
                judge, example, extraction, args.judge_format_retries
            )
        example["extraction"] = extraction
        example["judgement"] = judgement
        scored[sample_index] = example
        if index % args.save_every == 0:
            atomic_write_json(
                args.output,
                [scored[str(row["sample_index"])] for row in predictions if str(row["sample_index"]) in scored],
            )

    ordered = [scored[str(row["sample_index"])] for row in predictions]
    atomic_write_json(args.output, ordered)
    metrics = calculate_metrics(ordered)
    metrics["evaluation_protocol"] = {
        "benchmark": "MathVerse",
        "scoring_mode": args.scoring_mode,
        "official_comparable": args.scoring_mode == "official_judge",
        "judge": judge_metadata(args) if judge else None,
        "two_stage_evaluation": bool(judge),
        "trunk_response_last_words": args.trunk_response,
        "data_revision": MATHVERSE_DATA_REVISION,
        "evaluator_revision": MATHVERSE_EVALUATOR_REVISION,
    }
    metrics["inference_run"] = prediction_run_metadata(args.predictions)
    atomic_write_json(args.metrics, metrics)
    overall = metrics["overall"]
    print(
        f"MathVerse accuracy: {overall['accuracy'] * 100:.2f}% "
        f"({overall['correct']}/{overall['total']})"
    )
    if judge is None:
        print("Note: strict mode is a cheap diagnostic and is not leaderboard-equivalent.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate MathVerse predictions with vLLM")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--data-file", type=Path, help="Override the local MathVerse JSON file")
    infer.add_argument("--variant", choices=("multimodal", "text_only"), default="multimodal")
    infer.add_argument("--prompt-style", choices=("cot", "direct"), default="cot")
    infer.set_defaults(func=run_inference)

    score = subparsers.add_parser("score", help="Extract and score MathVerse answers")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True, help="Per-example scored JSON")
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--scoring-mode", choices=("official_judge", "strict"), default="official_judge")
    score.add_argument("--trunk-response", type=int, default=-1, help="Judge only the last N response words")
    score.add_argument("--save-every", type=int, default=10)
    score.add_argument("--judge-format-retries", type=int, default=2)
    score.add_argument("--resume", action="store_true")
    score.add_argument("--overwrite", action="store_true")
    add_judge_arguments(score)
    score.set_defaults(func=run_scoring, judge_max_tokens=256)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
