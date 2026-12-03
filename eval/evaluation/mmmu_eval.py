#!/usr/bin/env python3
"""Standalone vLLM inference and official-aligned scoring for MMMU.

The default protocol evaluates the 900-example public validation split across
30 subjects. It supports both multiple-choice and open questions and up to
seven interleaved images per example. No LLM judge is used.

Upstream reference: https://github.com/MMMU-Benchmark/MMMU
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import random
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
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "MMMU"
MMMU_DATA_REVISION = "98e6ac0cb9b7b2cd2c991b85a50762edc4aedc68"
MMMU_EVALUATOR_REVISION = "268471d0d488258990025331c7528359c324aa25"

DOMAIN_TO_SUBJECTS = {
    "Art and Design": ["Art", "Art_Theory", "Design", "Music"],
    "Business": ["Accounting", "Economics", "Finance", "Manage", "Marketing"],
    "Science": ["Biology", "Chemistry", "Geography", "Math", "Physics"],
    "Health and Medicine": [
        "Basic_Medical_Science",
        "Clinical_Medicine",
        "Diagnostics_and_Laboratory_Medicine",
        "Pharmacy",
        "Public_Health",
    ],
    "Humanities and Social Science": ["History", "Literature", "Sociology", "Psychology"],
    "Tech and Engineering": [
        "Agriculture",
        "Architecture_and_Engineering",
        "Computer_Science",
        "Electronics",
        "Energy_and_Power",
        "Materials",
        "Mechanical_Engineering",
    ],
}
# Preserve CAT_SHORT2LONG insertion order from the pinned evaluator. This also
# makes its seed-42 fallback choices reproducible when multiple responses are
# unparseable.
SUBJECTS = [
    "Accounting",
    "Agriculture",
    "Architecture_and_Engineering",
    "Art",
    "Art_Theory",
    "Basic_Medical_Science",
    "Biology",
    "Chemistry",
    "Clinical_Medicine",
    "Computer_Science",
    "Design",
    "Diagnostics_and_Laboratory_Medicine",
    "Economics",
    "Electronics",
    "Energy_and_Power",
    "Finance",
    "Geography",
    "History",
    "Literature",
    "Manage",
    "Marketing",
    "Materials",
    "Math",
    "Mechanical_Engineering",
    "Music",
    "Pharmacy",
    "Physics",
    "Psychology",
    "Public_Health",
    "Sociology",
]
SUBJECT_TO_DOMAIN = {subject: domain for domain, subjects in DOMAIN_TO_SUBJECTS.items() for subject in subjects}
EXPECTED_VALIDATION_IDS = {
    f"validation_{subject}_{index}"
    for subject in SUBJECTS
    for index in range(1, 31)
}


def parquet_paths(data_root: Path, split: str) -> list[Path]:
    paths = []
    for subject in SUBJECTS:
        matches = sorted((data_root / "data").glob(f"{subject}_{split}-*.parquet"))
        if not matches:
            raise FileNotFoundError(
                f"No MMMU {split} Parquet shard for {subject} under {data_root / 'data'}"
            )
        paths.extend(matches)
    return paths


def _subject_from_path(path: Path, split: str) -> str:
    suffix = f"_{split}-"
    if suffix not in path.name:
        raise ValueError(f"Cannot infer MMMU subject from {path}")
    return path.name.split(suffix, 1)[0]


def load_examples(data_root: Path, split: str = "validation") -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in parquet_paths(data_root, split):
        subject = _subject_from_path(path, split)
        for row in pq.read_table(path).to_pylist():
            sample_id = str(row["id"])
            if sample_id in seen:
                raise ValueError(f"Duplicate MMMU id: {sample_id}")
            seen.add(sample_id)
            row["id"] = sample_id
            row["subject"] = subject
            row["domain"] = SUBJECT_TO_DOMAIN[subject]
            row["options_list"] = ast.literal_eval(row.get("options") or "[]")
            # The Hugging Face Parquet schema stores every answer as a string.
            # Three open questions encode the official alternative-answer list
            # as a Python-list literal; recover the list used by eval_open.
            if row["question_type"] == "open":
                answer = row.get("answer")
                if isinstance(answer, str) and answer.startswith("["):
                    parsed_answer = ast.literal_eval(answer)
                    if not isinstance(parsed_answer, list):
                        raise ValueError(f"Invalid MMMU answer list for id={sample_id}")
                    row["answer"] = parsed_answer
            row["image_count"] = sum(row.get(f"image_{index}") is not None for index in range(1, 8))
            if row["question_type"] not in {"multiple-choice", "open"}:
                raise ValueError(
                    f"Unsupported question_type for MMMU id={sample_id}: {row['question_type']}"
                )
            examples.append(row)
    return examples


def build_prompt(example: dict[str, Any]) -> tuple[str, list[str], dict[str, str]]:
    question = str(example["question"])
    options = list(example.get("options_list") or [])
    all_choices: list[str] = []
    index2ans: dict[str, str] = {}
    if example["question_type"] == "multiple-choice":
        option_text = ""
        for index, option in enumerate(options):
            letter = chr(ord("A") + index)
            all_choices.append(letter)
            index2ans[letter] = str(option)
            option_text += f"({letter}) {option}\n"
        # Match configs/llava1.5.yaml after YAML parsing. The block scalar's
        # visual blank lines fold to one newline between the question/options
        # and two newlines between the final option and the instruction.
        prompt = (
            f"{question}\n{option_text}\n"
            'Please show your choice in the "answer" field with only the choice '
            'letter, e.g. {"answer":"C"}.'
        )
    else:
        prompt = (
            f"{question}\nPlease provide only the final answer using a single "
            "word, short phrase, or number."
        )
    return prompt, all_choices, index2ans


def _image_extension(raw: bytes) -> str:
    with Image.open(io.BytesIO(raw)) as image:
        image_format = (image.format or "PNG").lower()
    return ".jpg" if image_format == "jpeg" else f".{image_format}"


def resolve_images(data_root: Path, example: dict[str, Any]) -> dict[int, Path]:
    image_dir = data_root / "images" / example["subject"]
    resolved: dict[int, Path] = {}
    for index in range(1, 8):
        payload = example.get(f"image_{index}")
        if payload is None:
            continue
        raw = payload.get("bytes") if isinstance(payload, dict) else None
        if not raw:
            raise ValueError(f"MMMU id={example['id']} image_{index} has no bytes")
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", example["id"])
        path = image_dir / f"{safe_id}_image_{index}{_image_extension(raw)}"
        if not path.exists():
            image_dir.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        resolved[index] = path
    if not resolved:
        raise ValueError(f"MMMU id={example['id']} has no image")
    return resolved


def build_interleaved_content(prompt: str, images: dict[int, Path]) -> list[dict[str, Any]]:
    """Replace the first occurrence of each <image N> with its image payload."""
    parts = re.split(r"(<image (\d+)>)", prompt)
    content: list[dict[str, Any]] = []
    inserted: set[int] = set()
    cursor = 0
    while cursor < len(parts):
        text = parts[cursor]
        if cursor + 2 < len(parts) and re.fullmatch(r"<image \d+>", parts[cursor + 1] or ""):
            if text:
                content.append({"type": "text", "text": text})
            marker = parts[cursor + 1]
            index = int(parts[cursor + 2])
            if index in images and index not in inserted:
                content.append({"type": "image_path", "path": images[index]})
                inserted.add(index)
            else:
                content.append({"type": "text", "text": marker})
            cursor += 3
        else:
            if text:
                content.append({"type": "text", "text": text})
            cursor += 1

    for index, path in images.items():
        if index not in inserted:
            content.append({"type": "text", "text": f"\n\nAdditional image {index}:\n"})
            content.append({"type": "image_path", "path": path})
    return content


def _select_examples(examples: list[dict[str, Any]], start: int, maximum: int) -> list[dict[str, Any]]:
    if start < 0:
        raise ValueError("--start-index must be non-negative")
    selected = examples[start:]
    if maximum > 0:
        selected = selected[:maximum]
    return selected


def _prediction_row(
    example: dict[str, Any], response: str, all_choices: list[str], index2ans: dict[str, str]
) -> dict[str, Any]:
    keep = [
        "id",
        "subject",
        "domain",
        "question",
        "options",
        "answer",
        "question_type",
        "subfield",
        "topic_difficulty",
        "img_type",
        "image_count",
    ]
    row = {key: example.get(key) for key in keep}
    row["all_choices"] = all_choices
    row["index2ans"] = index2ans
    row["response"] = response
    return row


def run_inference(args: argparse.Namespace) -> None:
    data_root = args.data_root.resolve()
    examples = _select_examples(
        load_examples(data_root, args.split), args.start_index, args.max_samples
    )
    partial = validate_output_policy(args.output, args.resume, args.overwrite)
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("MMMU prediction JSON must be an array")
        completed.update({str(row["id"]): row for row in final})
    if args.resume:
        for row in read_jsonl_tolerant(partial):
            completed[str(row["id"])] = row

    valid = {example["id"] for example in examples}
    foreign = set(completed) - valid
    if foreign:
        raise ValueError(f"Resume file contains MMMU ids outside this run: {sorted(foreign)[:5]}")
    pending = [example for example in examples if example["id"] not in completed]
    print(
        f"MMMU {args.split}: total={len(examples)} completed={len(completed)} "
        f"pending={len(pending)}"
    )
    if pending:
        generator = VLLMChatGenerator(args)
        for batch in batched(pending, args.batch_size):
            requests: list[dict[str, Any]] = []
            prompt_info: list[tuple[list[str], dict[str, str]]] = []
            for example in batch:
                prompt, choices, index2ans = build_prompt(example)
                images = resolve_images(data_root, example)
                requests.append(
                    {
                        "prompt": prompt,
                        "content": build_interleaved_content(prompt, images),
                    }
                )
                prompt_info.append((choices, index2ans))
            responses = generator.generate(requests)
            rows = [
                _prediction_row(example, response, choices, index2ans)
                for example, response, (choices, index2ans) in zip(
                    batch, responses, prompt_info, strict=True
                )
            ]
            completed.update({str(row["id"]): row for row in rows})
            append_jsonl(partial, rows)

    ordered = [completed[example["id"]] for example in examples]
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    metadata = inference_run_metadata(
        args,
        benchmark="MMMU",
        protocol={
            "split": args.split,
            "shot_count": 0,
            "prompt": "Qwen thinking final-JSON/short-answer templates",
            "subject_count": len(SUBJECTS),
            "selected_count": len(examples),
            "start_index": args.start_index,
            "data_revision": MMMU_DATA_REVISION,
            "answer_source": "answer field in pinned MMMU Parquet revision",
            "evaluator_revision": MMMU_EVALUATOR_REVISION,
        },
    )
    atomic_write_json(Path(str(args.output) + ".run.json"), metadata)
    print(f"Saved {len(ordered)} predictions to {args.output}")


def _normalize_choice(value: Any, all_choices: list[str]) -> str | None:
    text = re.sub(r"[*_`]", "", str(value).strip())
    text = re.sub(
        r"\\(?:text|mathrm|mathbf)\{\s*([A-Z])\s*\}",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    match = re.fullmatch(
        r"(?:(?:option|choice)\s*)?[\(\[]?\s*([A-Z])\s*[\)\]]?[.。]?",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    answer = match.group(1).upper()
    return answer if answer in all_choices else None


def _extract_boxed_payloads(response: str) -> list[tuple[int, str]]:
    payloads: list[tuple[int, str]] = []
    marker = r"\boxed{"
    start = 0
    while True:
        marker_index = response.find(marker, start)
        if marker_index < 0:
            break
        payload_start = marker_index + len(marker)
        depth = 1
        index = payload_start
        while index < len(response) and depth:
            if response[index] == "{":
                depth += 1
            elif response[index] == "}":
                depth -= 1
            index += 1
        if depth == 0:
            payloads.append((index, response[payload_start : index - 1].strip()))
            start = index
        else:
            break
    return payloads


def _choice_from_json(value: Any, all_choices: list[str]) -> str | None:
    if isinstance(value, str):
        return _normalize_choice(value, all_choices)
    if not isinstance(value, dict):
        return None
    for key in ("answer", "choice", "option"):
        if key in value:
            answer = _normalize_choice(value[key], all_choices)
            if answer:
                return answer
    return None


def explicit_choice_extract(response: str, all_choices: list[str]) -> str | None:
    """Return the last explicit final choice from common Qwen answer formats."""
    text = str(response).strip()
    direct = _normalize_choice(text, all_choices)
    if direct:
        return direct

    candidates: list[tuple[int, str]] = []
    for end, payload in _extract_boxed_payloads(text):
        answer = _normalize_choice(payload, all_choices)
        if not answer:
            try:
                answer = _choice_from_json(json.loads(payload), all_choices)
            except json.JSONDecodeError:
                pass
        if answer:
            candidates.append((end, answer))

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, end = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        answer = _choice_from_json(value, all_choices)
        if answer:
            candidates.append((match.start() + end, answer))

    marker_patterns = [
        re.compile(
            r"(?i)(?:final\s+answer|correct\s+answer|最终答案)"
            r"\s*(?:is|:|：|为|是|=)?\s*[*_`]*[\(\[]?\s*([A-Z])\s*[\)\]]?"
        ),
        re.compile(
            r"(?i)(?:answer|choice|option|答案|选项|选择)"
            r"\s*(?:is|:|：|为|是|=)\s*[*_`]*[\(\[]?\s*([A-Z])\s*[\)\]]?"
        ),
    ]
    for marker_pattern in marker_patterns:
        for match in marker_pattern.finditer(text):
            answer = match.group(1).upper()
            if answer in all_choices:
                candidates.append((match.end(), answer))

    return max(candidates, key=lambda item: item[0])[1] if candidates else None


# Prefer explicit final-answer formats, then preserve the pinned evaluator's
# permissive option/text matching and seeded random fallback.
def parse_multi_choice_response(
    response: str, all_choices: list[str], index2ans: dict[str, str], rng: random.Random
) -> str:
    explicit = explicit_choice_extract(response, all_choices)
    if explicit:
        return explicit
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "
    index_ans = True
    ans_with_brack = False
    candidates: list[str] = []
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True
    if not candidates:
        for choice in all_choices:
            if f" {choice} " in response:
                candidates.append(choice)
    if not candidates and len(response.split()) > 5:
        for index, answer in index2ans.items():
            if answer.lower() in response.lower():
                candidates.append(index)
                index_ans = False
    if not candidates:
        return rng.choice(all_choices)
    if len(candidates) == 1:
        return candidates[0]
    if index_ans and ans_with_brack:
        positions = [response.rfind(f"({candidate})") for candidate in candidates]
    elif index_ans:
        positions = [response.rfind(f" {candidate} ") for candidate in candidates]
    else:
        positions = [response.lower().rfind(index2ans[candidate].lower()) for candidate in candidates]
    return candidates[max(range(len(positions)), key=positions.__getitem__)]


def check_is_number(value: str) -> bool:
    try:
        float(value.replace(",", ""))
        return True
    except ValueError:
        return False


def normalize_str(value: str) -> list[str | float]:
    value = value.strip()
    if check_is_number(value):
        return [round(float(value.replace(",", "")), 2)]
    value = value.lower()
    if len(value) == 1:
        return [" " + value, value + " "]
    return [value]


def extract_numbers(value: str) -> list[str]:
    numbers_with_commas = re.findall(r"-?\b\d{1,3}(?:,\d{3})+\b", value)
    scientific = re.findall(r"-?\d+(?:\.\d+)?[eE][+-]?\d+", value)
    simple = re.findall(r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])", value)
    return numbers_with_commas + scientific + simple


def _open_answer_from_json(value: Any) -> str | None:
    if not isinstance(value, dict):
        return str(value) if isinstance(value, (str, int, float)) else None
    for key in ("answer", "result", "response"):
        if key in value and isinstance(value[key], (str, int, float)):
            return str(value[key])
    return None


def explicit_open_answer_extract(response: str) -> str | None:
    """Return the last explicit open answer from JSON, boxed, or labelled output."""
    text = str(response).strip()
    candidates: list[tuple[int, str]] = []
    for end, payload in _extract_boxed_payloads(text):
        answer: str | None = None
        try:
            answer = _open_answer_from_json(json.loads(payload))
        except json.JSONDecodeError:
            answer = payload
        if answer and answer.strip():
            candidates.append((end, answer.strip()))

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, end = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        answer = _open_answer_from_json(value)
        if answer and answer.strip():
            candidates.append((match.start() + end, answer.strip()))

    marker_pattern = re.compile(
        r"(?im)(?:final\s+answer|answer|result)\s*(?:is|:|：|为|是)\s*"
        r"[*_`]*([^\n]+?)\s*[*_`]*(?:$|\n)"
    )
    for match in marker_pattern.finditer(text):
        answer = match.group(1).strip().strip(".。")
        if answer:
            candidates.append((match.end(), answer))

    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def parse_open_response(response: str) -> list[str | float]:
    explicit = explicit_open_answer_extract(response)
    if explicit:
        response = explicit
    response = response.strip().strip(".").lower()
    sub_responses = re.split(r"\.\s(?=[A-Z])|\n", response)
    indicators = ["could be ", "so ", "is ", "thus ", "therefore ", "final ", "answer ", "result "]
    key_responses: list[str] = []
    for index, sub_response in enumerate(sub_responses):
        current_indicators = indicators + (["="] if index == len(sub_responses) - 1 else [])
        shortest: str | None = None
        for indicator in current_indicators:
            if indicator in sub_response:
                ending = sub_response.split(indicator)[-1].strip()
                if not shortest or len(ending) < len(shortest):
                    shortest = ending
        if shortest and shortest not in [":", ",", ".", "!", "?", ";", "'"]:
            key_responses.append(shortest)
    if not key_responses:
        key_responses = [response]
    predictions = list(key_responses)
    for key_response in key_responses:
        predictions.extend(extract_numbers(key_response))
    normalized: list[str | float] = []
    for prediction in predictions:
        normalized.extend(normalize_str(prediction))
    return list(set(normalized))


def eval_open(gold: str | list[str], predictions: list[str | float]) -> bool:
    answers = gold if isinstance(gold, list) else [gold]
    normalized_answers: list[str | float] = []
    for answer in answers:
        normalized_answers.extend(normalize_str(str(answer)))
    for prediction in predictions:
        if isinstance(prediction, str):
            if any(isinstance(answer, str) and answer in prediction for answer in normalized_answers):
                return True
        elif prediction in normalized_answers:
            return True
    return False


def _metric(flags: Iterable[bool]) -> dict[str, Any]:
    values = list(flags)
    correct = sum(values)
    return {"accuracy": correct / len(values) if values else None, "correct": correct, "total": len(values)}


def calculate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {"overall": _metric(bool(row["correct"]) for row in results)}
    for field in ("domain", "subject", "question_type", "subfield", "topic_difficulty", "img_type"):
        groups: defaultdict[str, list[bool]] = defaultdict(list)
        for row in results:
            groups[str(row.get(field, "unknown"))].append(bool(row["correct"]))
        metrics[field] = {name: _metric(flags) for name, flags in sorted(groups.items())}
    return metrics


def run_scoring(args: argparse.Namespace) -> None:
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("MMMU predictions must be a non-empty JSON array")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Score output exists; use --overwrite: {args.output}")
    data_root = getattr(args, "data_root", DEFAULT_DATA_ROOT).resolve()
    ground_truth = {example["id"]: example for example in load_examples(data_root)}
    prediction_ids = [str(row.get("id")) for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("MMMU predictions contain duplicate ids")
    unknown = set(prediction_ids) - set(ground_truth)
    if unknown:
        raise ValueError(f"MMMU predictions contain unknown ids: {sorted(unknown)[:5]}")
    rng = random.Random(args.fallback_seed)
    scored: list[dict[str, Any]] = []
    for original in predictions:
        example = ground_truth[str(original["id"])]
        _prompt, all_choices, index2ans = build_prompt(example)
        row = _prediction_row(
            example, str(original.get("response", "")), all_choices, index2ans
        )
        if row["question_type"] == "multiple-choice":
            extraction: Any = parse_multi_choice_response(
                str(row.get("response", "")),
                list(row["all_choices"]),
                dict(row["index2ans"]),
                rng,
            )
            correct = extraction == row["answer"]
        else:
            extraction = parse_open_response(str(row.get("response", "")))
            correct = eval_open(row["answer"], extraction)
        row["extraction"] = extraction
        row["correct"] = correct
        scored.append(row)
    atomic_write_json(args.output, scored)
    metrics = calculate_metrics(scored)
    subject_counts = Counter(str(row.get("subject")) for row in scored)
    scored_ids = {str(row.get("id")) for row in scored}
    complete_validation = (
        len(scored) == 900
        and scored_ids == EXPECTED_VALIDATION_IDS
        and subject_counts == Counter({subject: 30 for subject in SUBJECTS})
    )
    metrics["evaluation_protocol"] = {
        "benchmark": "MMMU",
        "split": "validation",
        "official_comparable": False,
        "official_dataset_complete": complete_validation,
        "requires_llm_judge": False,
        "multiple_choice_parser": (
            "last explicit JSON/boxed/final-answer choice, then pinned evaluator fallback"
        ),
        "multiple_choice_unparseable_fallback": "random choice",
        "open_parser": (
            "last explicit JSON/boxed/final-answer value, then pinned evaluator normalization"
        ),
        "fallback_seed": args.fallback_seed,
        "data_revision": MMMU_DATA_REVISION,
        "answer_source": "answer field stored in prediction from pinned MMMU Parquet revision",
        "evaluator_revision": MMMU_EVALUATOR_REVISION,
    }
    metrics["inference_run"] = prediction_run_metadata(args.predictions)
    atomic_write_json(args.metrics, metrics)
    overall = metrics["overall"]
    print(
        f"MMMU accuracy: {overall['accuracy'] * 100:.2f}% "
        f"({overall['correct']}/{overall['total']})"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    infer = subparsers.add_parser("infer", help="Generate MMMU predictions with vLLM")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--split", choices=("validation",), default="validation")
    infer.set_defaults(
        func=run_inference,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        max_tokens=8192,
        max_images_per_prompt=7,
    )

    score = subparsers.add_parser("score", help="Parse and score MMMU responses")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument("--fallback-seed", type=int, default=42)
    score.add_argument("--overwrite", action="store_true")
    score.set_defaults(func=run_scoring)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
