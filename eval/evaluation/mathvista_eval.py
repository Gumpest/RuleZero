#!/usr/bin/env python3
"""Independent vLLM inference and official-style scoring for MathVista.

The implementation follows the upstream three-stage protocol:
1. generate a free-form response from the dataset-provided zero-shot query;
2. extract a short answer (official mode uses an LLM judge);
3. deterministically normalize by answer type and compare with ground truth.

Upstream reference: https://github.com/lupantech/MathVista
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq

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


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "MathVista"
MATHVISTA_DATA_REVISION = "2b6ad69445fbb5695c9b165475e8decdbeb97747"
MATHVISTA_EVALUATOR_REVISION = "c5acd37d75a8c8f9756cb66c78fe2e54fa2c31fb"

OFFICIAL_EXTRACTION_DEMOS = r"""
Please read the following example. Then extract the answer from the model response and type it at the end of the prompt.

Hint: Please answer the question requiring an integer answer and provide the final value, e.g., 1, 2, 3, at the end.
Question: Which number is missing?

Model response: The number missing in the sequence is 14.

Extracted answer: 14

Hint: Please answer the question requiring a floating-point number with one decimal place and provide the final value, e.g., 1.2, 1.3, 1.4, at the end.
Question: What is the fraction of females facing the camera?

Model response: The fraction of females facing the camera is 0.6, which means that six out of ten females in the group are facing the camera.

Extracted answer: 0.6

Hint: Please answer the question requiring a floating-point number with two decimal places and provide the final value, e.g., 1.23, 1.34, 1.45, at the end.
Question: How much money does Luca need to buy a sour apple candy and a butterscotch candy? (Unit: $)

Model response: Luca needs $1.45 to buy a sour apple candy and a butterscotch candy.

Extracted answer: 1.45

Hint: Please answer the question requiring a Python list as an answer and provide the final list, e.g., [1, 2, 3], [1.2, 1.3, 1.4], at the end.
Question: Between which two years does the line  graph saw its maximum peak?

Model response: The line graph saw its maximum peak between 2007 and 2008.

Extracted answer: [2007, 2008]

Hint: Please answer the question and provide the correct option letter, e.g., A, B, C, D, at the end.
Question: What fraction of the shape is blue?
Choices:
(A) 3/11
(B) 8/11
(C) 6/11
(D) 3/5

Model response: The correct answer is (B) 8/11.

Extracted answer: B
""".strip()


def parquet_paths(data_root: Path, split: str) -> list[Path]:
    data_dir = data_root / "data"
    if split == "testmini":
        paths = sorted(data_dir.glob("testmini-*.parquet"))
    elif split == "test":
        paths = sorted(data_dir.glob("test-*.parquet"))
    else:
        raise ValueError(f"Unsupported MathVista split: {split}")
    if not paths:
        raise FileNotFoundError(f"No Parquet shards found for {split} under {data_dir}")
    return paths


def load_problems(data_root: Path, split: str) -> list[dict[str, Any]]:
    columns = [
        "pid",
        "question",
        "image",
        "choices",
        "unit",
        "precision",
        "answer",
        "question_type",
        "answer_type",
        "metadata",
        "query",
    ]
    table = pq.read_table(parquet_paths(data_root, split), columns=columns)
    problems = table.to_pylist()
    seen: set[str] = set()
    for problem in problems:
        pid = str(problem["pid"])
        if pid in seen:
            raise ValueError(f"Duplicate MathVista pid: {pid}")
        seen.add(pid)
        problem["pid"] = pid
    return problems


def resolve_image(data_root: Path, problem: dict[str, Any]) -> Path:
    relative = Path(problem["image"])
    candidates = [data_root / relative, data_root / "images" / relative.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Image for pid {problem['pid']} not found: {candidates}")


def _select_problems(problems: list[dict[str, Any]], start: int, maximum: int) -> list[dict[str, Any]]:
    selected = problems[start:]
    if maximum > 0:
        selected = selected[:maximum]
    return selected


def run_inference(args: argparse.Namespace) -> None:
    data_root = args.data_root.resolve()
    problems = _select_problems(load_problems(data_root, args.split), args.start_index, args.max_samples)
    partial = validate_output_policy(args.output, args.resume, args.overwrite)

    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, dict):
            raise ValueError("MathVista prediction JSON must be keyed by pid")
        completed.update({str(key): value for key, value in final.items()})
    if args.resume:
        for row in read_jsonl_tolerant(partial):
            completed[str(row["pid"])] = row

    valid = {problem["pid"] for problem in problems}
    foreign = set(completed) - valid
    if foreign:
        raise ValueError(f"Resume file contains pids outside this selected run: {sorted(foreign)[:5]}")

    pending = [problem for problem in problems if problem["pid"] not in completed]
    print(f"MathVista {args.split}: total={len(problems)} completed={len(completed)} pending={len(pending)}")
    if pending:
        generator = VLLMChatGenerator(args)
        for batch in batched(pending, args.batch_size):
            requests = [
                {
                    "prompt": problem["query"],
                    "image_path": resolve_image(data_root, problem),
                }
                for problem in batch
            ]
            responses = generator.generate(requests)
            checkpoint_rows: list[dict[str, Any]] = []
            for problem, response in zip(batch, responses, strict=True):
                result = dict(problem)
                result["response"] = response
                completed[problem["pid"]] = result
                checkpoint_rows.append(result)
            append_jsonl(partial, checkpoint_rows)

    ordered = {problem["pid"]: completed[problem["pid"]] for problem in problems}
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    metadata = inference_run_metadata(
        args,
        benchmark="MathVista",
        protocol={
            "split": args.split,
            "prompt": "dataset query field (official zero-shot, answer-type-aware query)",
            "data_revision": MATHVISTA_DATA_REVISION,
            "evaluator_revision": MATHVISTA_EVALUATOR_REVISION,
            "selected_count": len(problems),
            "start_index": args.start_index,
        },
    )
    atomic_write_json(Path(str(args.output) + ".run.json"), metadata)
    print(f"Saved {len(ordered)} predictions to {args.output}")


def create_official_extraction_prompt(query: str, response: str) -> str:
    return f"{OFFICIAL_EXTRACTION_DEMOS}\n\n{query}\n\n{response}\n\nExtracted answer: "


def local_extract(response: str, problem: dict[str, Any]) -> str:
    """Deterministic fallback; useful for smoke tests, not leaderboard parity."""
    response = response.strip()
    if not response:
        return ""
    boxed = re.findall(r"\\boxed\s*\{([^{}]+)\}", response)
    if boxed:
        return boxed[-1].strip()
    final = re.findall(r"(?im)(?:final answer|answer)\s*(?:is|:)?\s*([^\n]+)", response)
    if final:
        candidate = final[-1].strip().strip(".$")
    else:
        candidate = response.splitlines()[-1].strip().strip(".$")

    if problem["question_type"] == "multi_choice":
        letters = re.findall(r"(?<![A-Za-z])\(?([A-Z])\)?(?![A-Za-z])", candidate.upper())
        if letters:
            return letters[-1]
    if problem["answer_type"] in {"integer", "float"}:
        numbers = re.findall(r"[-+]?(?:\d+(?:,\d{3})*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", candidate)
        if numbers:
            return numbers[-1].replace(",", "")
    if problem["answer_type"] == "list":
        lists = re.findall(r"\[[^\[\]]*\]", response)
        if lists:
            return lists[-1]
    return candidate


def extract_answer(
    problem: dict[str, Any],
    judge: JudgeClient | None,
    quick_extract: bool,
) -> str:
    response = str(problem.get("response", ""))
    if not response:
        return ""
    choices = problem.get("choices") or []
    if problem["question_type"] == "multi_choice" and response in choices:
        return response
    if problem["answer_type"] == "integer":
        try:
            return str(int(response))
        except (TypeError, ValueError):
            pass
    if problem["answer_type"] == "float":
        try:
            return str(float(response))
        except (TypeError, ValueError):
            pass
    if quick_extract:
        match = re.search(r'The answer is "(.*)"\.', response)
        if match:
            return match.group(1)
    if judge is None:
        return local_extract(response, problem)
    extraction = judge.complete(create_official_extraction_prompt(problem["query"], response))
    return re.sub(r"^Extracted answer:\s*", "", extraction, flags=re.IGNORECASE).strip()


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def normalize_extracted_answer(
    extraction: Any,
    choices: list[str] | None,
    question_type: str,
    answer_type: str,
    precision: float | int | None,
    ignore_empty_extractions: bool = False,
) -> str | None:
    """Match the upstream MathVista normalization semantics."""
    if question_type == "multi_choice":
        if isinstance(extraction, str):
            extraction = extraction.strip()
        else:
            try:
                extraction = str(extraction)
            except Exception:
                extraction = ""
        if ignore_empty_extractions and not extraction:
            return None
        choices = choices or []
        if not choices:
            return None
        letters = re.findall(r"\(([a-zA-Z])\)", extraction)
        if letters:
            extraction = letters[0].upper()
        option_letters = [chr(ord("A") + index) for index in range(len(choices))]
        if extraction in option_letters:
            return choices[option_letters.index(extraction)]
        return min(choices, key=lambda choice: levenshtein(extraction, choice))
    if answer_type == "integer":
        try:
            return str(int(float(extraction)))
        except (TypeError, ValueError):
            return None
    if answer_type == "float":
        try:
            return str(round(float(extraction), int(precision)))
        except (TypeError, ValueError):
            return None
    if answer_type == "list":
        try:
            return str(extraction)
        except Exception:
            return None
    return None


def _metric(correct: int, total: int) -> dict[str, Any]:
    return {"accuracy": correct / total if total else None, "correct": correct, "total": total}


def calculate_metrics(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    correct = sum(bool(problem["true_false"]) for problem in results.values())
    scores: dict[str, Any] = {"average": _metric(correct, len(results))}
    keys = [
        "question_type",
        "answer_type",
        "language",
        "source",
        "category",
        "task",
        "context",
        "grade",
        "skills",
    ]
    for key in keys:
        groups: defaultdict[str, list[bool]] = defaultdict(list)
        for problem in results.values():
            value = problem.get(key, problem.get("metadata", {}).get(key))
            values: Iterable[Any] = value if key == "skills" and isinstance(value, list) else [value]
            for item in values:
                groups[str(item)].append(bool(problem["true_false"]))
        scores[key] = {
            value: _metric(sum(flags), len(flags))
            for value, flags in sorted(groups.items())
            if value != "None"
        }
    return scores


def run_scoring(args: argparse.Namespace) -> None:
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    predictions = read_json(args.predictions)
    if not isinstance(predictions, dict):
        raise ValueError("MathVista predictions must be a JSON object keyed by pid")
    if not predictions:
        raise ValueError("Prediction file is empty")
    judge = JudgeClient(args) if args.extraction_mode == "official_judge" else None

    scored: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        existing = read_json(args.output)
        if not isinstance(existing, dict):
            raise ValueError("Existing score output must be keyed by pid")
        scored = {str(key): value for key, value in existing.items()}
    elif args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Score output exists; use --resume or --overwrite: {args.output}")

    for index, (pid, original) in enumerate(predictions.items(), 1):
        if args.resume and pid in scored and "true_false" in scored[pid]:
            continue
        problem = dict(original)
        answer = problem.get("answer")
        if answer is None or str(answer) == "":
            raise ValueError("MathVista test has no public labels; score testmini or submit test predictions officially")
        extraction = extract_answer(problem, judge, args.quick_extract)
        prediction = normalize_extracted_answer(
            extraction,
            problem.get("choices"),
            problem["question_type"],
            problem["answer_type"],
            problem.get("precision"),
            args.ignore_empty_extractions,
        )
        problem["extraction"] = extraction
        problem["prediction"] = prediction
        problem["true_false"] = prediction == str(answer)
        scored[pid] = problem
        if index % args.save_every == 0:
            atomic_write_json(args.output, scored)

    ordered = {pid: scored[pid] for pid in predictions}
    atomic_write_json(args.output, ordered)
    metrics = calculate_metrics(ordered)
    metrics["evaluation_protocol"] = {
        "benchmark": "MathVista",
        "extraction_mode": args.extraction_mode,
        "official_comparable": args.extraction_mode == "official_judge",
        "judge": judge_metadata(args) if judge else None,
        "quick_extract": args.quick_extract,
        "ignore_empty_extractions": args.ignore_empty_extractions,
        "data_revision": MATHVISTA_DATA_REVISION,
        "evaluator_revision": MATHVISTA_EVALUATOR_REVISION,
    }
    metrics["inference_run"] = prediction_run_metadata(args.predictions)
    atomic_write_json(args.metrics, metrics)
    average = metrics["average"]
    print(
        f"MathVista accuracy: {average['accuracy'] * 100:.2f}% "
        f"({average['correct']}/{average['total']})"
    )
    if args.extraction_mode != "official_judge":
        print("Note: local extraction is deterministic but is not leaderboard-equivalent official extraction.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate MathVista predictions with vLLM")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--split", choices=("testmini", "test"), default="testmini")
    infer.set_defaults(func=run_inference)

    score = subparsers.add_parser("score", help="Extract, normalize, and score MathVista answers")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True, help="Per-example scored JSON")
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--extraction-mode", choices=("official_judge", "local"), default="official_judge")
    score.add_argument("--quick-extract", action="store_true", help="Enable the upstream quoted-answer shortcut")
    score.add_argument("--ignore-empty-extractions", action="store_true")
    score.add_argument("--save-every", type=int, default=20)
    score.add_argument("--resume", action="store_true")
    score.add_argument("--overwrite", action="store_true")
    add_judge_arguments(score)
    score.set_defaults(func=run_scoring, judge_max_tokens=1024)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
