#!/usr/bin/env python3
"""Local vLLM inference and deterministic official-aligned MMMU-Pro scoring.

The official benchmark headline is the arithmetic mean of ``standard_10``
and ``vision`` accuracy. ``standard_4`` is available as a diagnostic setting
but is not included in that headline.

Upstream references:
  - Dataset: https://huggingface.co/datasets/MMMU/MMMU_Pro
  - Evaluator: https://github.com/MMMU-Benchmark/MMMU/tree/main/mmmu-pro
"""

from __future__ import annotations

import argparse
import ast
import hashlib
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
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "MMMU-Pro"
MMMU_PRO_DATA_REVISION = "7e27b5ff8311a57918694b242f0471e5eea91bda"
MMMU_PRO_EVALUATOR_REVISION = "268471d0d488258990025331c7528359c324aa25"
EXPECTED_COUNT = 1730
EXPECTED_IDS_SHA256 = "10dfe99bbf3e75b097794fa3c033bd857a1a1100ddf15e61bb4bf6eedfaaebb9"
DIRECT_MAX_TOKENS = 128

SETTING_DIRECTORIES = {
    "standard_10": "standard_10",
    "standard_4": "standard_4",
    "vision": "vision",
}
SETTING_UPSTREAM_NAMES = {
    "standard_10": "standard (10 options)",
    "standard_4": "standard (4 options)",
    "vision": "vision",
}
EXPECTED_SHARDS = {"standard_10": 2, "standard_4": 2, "vision": 4}
EXPECTED_FILES = {
    "standard_10/test-00000-of-00002.parquet": {
        "size": 346140177,
        "sha256": "f0d8cb1f44d48a008fb91db03e93724ad1106e18ac8fe9dd5cb9549042f87e78",
    },
    "standard_10/test-00001-of-00002.parquet": {
        "size": 331852816,
        "sha256": "505bc523379f068d61fc5ebc6c4d8839c620274a501e6986fd3402936caec245",
    },
    "standard_4/test-00000-of-00002.parquet": {
        "size": 346050550,
        "sha256": "f2f72f6a6c8469dc3c8ffdfc39e2fc2c9afdba000abb0b7b4366721853768ce7",
    },
    "standard_4/test-00001-of-00002.parquet": {
        "size": 331803713,
        "sha256": "ef88bc912ad3613be3c64780825f3fb2aa11cd82e38cfa0e5a3bbdb3a799a3f2",
    },
    "vision/test-00000-of-00004.parquet": {
        "size": 423517251,
        "sha256": "bec48abe97462a7a806f323335a598da8afd5ec58c7ee9aa4c86f6785e5dd550",
    },
    "vision/test-00001-of-00004.parquet": {
        "size": 461933693,
        "sha256": "e9a5a6ab971df586000a5fb6a5895def69738d10848ad630bf67507b0984a44a",
    },
    "vision/test-00002-of-00004.parquet": {
        "size": 309453321,
        "sha256": "03aa6a463e990dfe45cf191a69abb471dc9c5b5d6d6b418450577d74027b614a",
    },
    "vision/test-00003-of-00004.parquet": {
        "size": 434946349,
        "sha256": "ecbea8e9915605af25fdef1318a3099d2a9f0447841a2e3e2542102092f82bec",
    },
}

PROMPTS = {
    "direct": {
        "standard": "Answer with the option letter from the given choices directly.",
        "vision": (
            "Answer with the option letter from the given choices directly. "
            "The last line of your response should be of the following format: "
            "'Answer: $LETTER' (without quotes) where LETTER is one of options."
        ),
    },
    "cot": {
        "standard": (
            "Answer the preceding multiple choice question. The last line of your "
            "response should be of the following format: 'Answer: $LETTER' (without "
            "quotes) where LETTER is one of options. Think step by step before answering."
        ),
        "vision": (
            "Write out the multiple-choice question in the image and then solve it. "
            "The last line of your response should be of the following format: "
            "'Answer: $LETTER' (without quotes) where LETTER is one of options. "
            "Think step by step before answering."
        ),
    },
}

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
SUBJECT_TO_DOMAIN = {
    subject: domain for domain, subjects in DOMAIN_TO_SUBJECTS.items() for subject in subjects
}


def configure_inference_profile(args: argparse.Namespace) -> argparse.Namespace:
    """Apply the fixed generation profile associated with the prompt mode."""
    if args.prompt_mode == "direct":
        if args.enable_thinking:
            raise ValueError("MMMU-Pro direct mode cannot use --enable-thinking")
        args.enable_thinking = False
        args.disable_thinking = True
        args.temperature = 0.0
        args.top_p = 1.0
        args.top_k = -1
        args.min_p = 0.0
        args.presence_penalty = 0.0
        args.repetition_penalty = 1.0
        args.max_tokens = min(args.max_tokens, DIRECT_MAX_TOKENS)
    elif args.prompt_mode == "cot":
        if args.disable_thinking:
            raise ValueError("MMMU-Pro cot mode cannot use --disable-thinking")
        args.enable_thinking = True
        args.disable_thinking = False
    else:
        raise ValueError(f"Unsupported MMMU-Pro prompt mode: {args.prompt_mode}")
    return args


class MMMUProArgumentParser(argparse.ArgumentParser):
    """Resolve prompt-mode-dependent inference defaults after CLI parsing."""

    def parse_args(
        self, args: list[str] | None = None, namespace: argparse.Namespace | None = None
    ) -> argparse.Namespace:
        parsed = super().parse_args(args, namespace)
        if getattr(parsed, "command", None) == "infer":
            configure_inference_profile(parsed)
        return parsed


def parquet_paths(data_root: Path, setting: str) -> list[Path]:
    if setting not in SETTING_DIRECTORIES:
        raise ValueError(f"Unsupported MMMU-Pro setting: {setting}")
    data_dir = data_root / "data" / SETTING_DIRECTORIES[setting]
    paths = sorted(data_dir.glob("test-*.parquet"))
    expected = EXPECTED_SHARDS[setting]
    if len(paths) != expected:
        raise FileNotFoundError(
            f"Expected {expected} MMMU-Pro {setting} shards under {data_dir}, found {len(paths)}"
        )
    return paths


def _parse_options(value: Any, sample_id: str) -> list[str]:
    options = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(options, list) or not options or len(options) > 26:
        raise ValueError(f"Invalid MMMU-Pro options for id={sample_id}: {value!r}")
    return [str(option) for option in options]


def load_examples(
    data_root: Path, setting: str = "standard_10", *, include_images: bool = True
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in parquet_paths(data_root, setting):
        columns: list[str] | None = None
        if not include_images:
            columns = [
                name
                for name in pq.read_schema(path).names
                if name != "image" and not re.fullmatch(r"image_\d+", name)
            ]
        for row in pq.read_table(path, columns=columns).to_pylist():
            sample_id = str(row["id"])
            if sample_id in seen:
                raise ValueError(f"Duplicate MMMU-Pro id in {setting}: {sample_id}")
            seen.add(sample_id)
            subject = str(row["subject"])
            if subject not in SUBJECT_TO_DOMAIN:
                raise ValueError(f"Unknown MMMU-Pro subject for id={sample_id}: {subject}")
            options = _parse_options(row.get("options"), sample_id)
            all_choices = [chr(ord("A") + index) for index in range(len(options))]
            answer = str(row["answer"])
            if answer not in all_choices:
                raise ValueError(
                    f"Answer {answer!r} is outside {all_choices} for MMMU-Pro id={sample_id}"
                )
            row.update(
                {
                    "id": sample_id,
                    "subject": subject,
                    "domain": SUBJECT_TO_DOMAIN[subject],
                    "options_list": options,
                    "option_count": len(options),
                    "setting": setting,
                    "source_split": sample_id.split("_", 1)[0],
                }
            )
            if include_images:
                if setting == "vision":
                    row["image_count"] = int(row.get("image") is not None)
                else:
                    row["image_count"] = sum(
                        row.get(f"image_{index}") is not None for index in range(1, 8)
                    )
            examples.append(row)
    return examples


def build_prompt(
    example: dict[str, Any], setting: str, prompt_mode: str
) -> tuple[str, list[str], dict[str, str]]:
    options = list(example["options_list"])
    all_choices = [chr(ord("A") + index) for index in range(len(options))]
    index2ans = dict(zip(all_choices, options, strict=True))
    if setting == "vision":
        prompt = PROMPTS[prompt_mode]["vision"]
    else:
        option_text = "\n".join(
            f"{letter}. {option}" for letter, option in zip(all_choices, options, strict=True)
        )
        prompt = f"{example['question']}\n{option_text}\n{PROMPTS[prompt_mode]['standard']}"
    return prompt, all_choices, index2ans


def _image_extension(raw: bytes) -> str:
    with Image.open(io.BytesIO(raw)) as image:
        image_format = (image.format or "PNG").lower()
    return ".jpg" if image_format == "jpeg" else f".{image_format}"


def resolve_images(
    data_root: Path, setting: str, example: dict[str, Any]
) -> dict[int, Path]:
    image_dir = data_root / "images" / setting / example["subject"]
    fields = {1: "image"} if setting == "vision" else {
        index: f"image_{index}" for index in range(1, 8)
    }
    resolved: dict[int, Path] = {}
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", example["id"])
    for index, field in fields.items():
        payload = example.get(field)
        if payload is None:
            continue
        raw = payload.get("bytes") if isinstance(payload, dict) else None
        if not raw:
            raise ValueError(f"MMMU-Pro id={example['id']} {field} has no bytes")
        suffix = "image" if setting == "vision" else field
        path = image_dir / f"{safe_id}_{suffix}{_image_extension(raw)}"
        if not path.exists():
            image_dir.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        resolved[index] = path
    if not resolved:
        raise ValueError(f"MMMU-Pro id={example['id']} has no image in setting={setting}")
    return resolved


IMAGE_MARKER = re.compile(r"<image\s+(\d+)>")


def build_request_content(
    prompt: str, setting: str, images: dict[int, Path]
) -> list[dict[str, Any]]:
    """Build content in the image-reference order used by the official scripts.

    Repeated markers intentionally repeat the corresponding image. Unreferenced
    extra image fields are ignored, matching ``origin_mmmu_doc_to_visual``.
    """
    if setting == "vision":
        if 1 not in images:
            raise ValueError("MMMU-Pro vision sample is missing its screenshot")
        return [
            {"type": "text", "text": prompt},
            {"type": "image_path", "path": images[1]},
        ]

    content: list[dict[str, Any]] = []
    cursor = 0
    for match in IMAGE_MARKER.finditer(prompt):
        if match.start() > cursor:
            content.append({"type": "text", "text": prompt[cursor : match.start()]})
        index = int(match.group(1))
        if index not in images:
            raise ValueError(f"Prompt references missing MMMU-Pro image_{index}")
        content.append({"type": "image_path", "path": images[index]})
        cursor = match.end()
    if cursor < len(prompt):
        content.append({"type": "text", "text": prompt[cursor:]})
    if not any(item["type"] == "image_path" for item in content):
        raise ValueError("MMMU-Pro standard prompt has no <image N> marker")
    return content


def _select_examples(
    examples: list[dict[str, Any]], start: int, maximum: int
) -> list[dict[str, Any]]:
    if start < 0:
        raise ValueError("--start-index must be non-negative")
    selected = examples[start:]
    return selected[:maximum] if maximum > 0 else selected


def _prediction_row(
    example: dict[str, Any],
    response: Any,
    all_choices: list[str],
    index2ans: dict[str, str],
) -> dict[str, Any]:
    keep = [
        "id",
        "setting",
        "subject",
        "domain",
        "source_split",
        "question",
        "options",
        "answer",
        "topic_difficulty",
        "img_type",
        "option_count",
        "image_count",
    ]
    row = {key: example.get(key) for key in keep if key in example}
    row["all_choices"] = all_choices
    row["index2ans"] = index2ans
    row["response"] = response
    return row


def run_inference(args: argparse.Namespace) -> None:
    configure_inference_profile(args)
    data_root = args.data_root.resolve()
    examples = _select_examples(
        load_examples(data_root, args.setting), args.start_index, args.max_samples
    )
    partial = validate_output_policy(args.output, args.resume, args.overwrite)
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("MMMU-Pro prediction JSON must be an array")
        completed.update({str(row["id"]): row for row in final})
    if args.resume:
        for row in read_jsonl_tolerant(partial):
            completed[str(row["id"])] = row

    valid = {example["id"] for example in examples}
    foreign = set(completed) - valid
    if foreign:
        raise ValueError(
            f"Resume file contains MMMU-Pro ids outside this run: {sorted(foreign)[:5]}"
        )
    pending = [example for example in examples if example["id"] not in completed]
    print(
        f"MMMU-Pro {args.setting}/{args.prompt_mode}: total={len(examples)} "
        f"completed={len(completed)} pending={len(pending)}"
    )
    if pending:
        generator = VLLMChatGenerator(args)
        for batch in batched(pending, args.batch_size):
            requests: list[dict[str, Any]] = []
            prompt_info: list[tuple[list[str], dict[str, str]]] = []
            for example in batch:
                prompt, choices, index2ans = build_prompt(
                    example, args.setting, args.prompt_mode
                )
                images = resolve_images(data_root, args.setting, example)
                requests.append(
                    {
                        "prompt": prompt,
                        "content": build_request_content(prompt, args.setting, images),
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
        benchmark="MMMU-Pro",
        protocol={
            "split": "test",
            "setting": args.setting,
            "upstream_setting": SETTING_UPSTREAM_NAMES[args.setting],
            "prompt_mode": args.prompt_mode,
            "prompt_source": "pinned official mmmu-pro/prompts.yaml",
            "shot_count": 0,
            "selected_count": len(examples),
            "start_index": args.start_index,
            "data_revision": MMMU_PRO_DATA_REVISION,
            "evaluator_revision": MMMU_PRO_EVALUATOR_REVISION,
        },
    )
    atomic_write_json(Path(str(args.output) + ".run.json"), metadata)
    print(f"Saved {len(ordered)} predictions to {args.output}")


def parse_multi_choice_response_with_method(
    response: Any,
    all_choices: list[str],
    index2ans: dict[str, str],
    rng: random.Random,
) -> tuple[str, str]:
    """Port the pinned official MMMU-Pro parser with seeded fallback."""
    if isinstance(response, str):
        last_answer_pos = response.rfind("Answer:")
        if last_answer_pos != -1:
            answer_str = response[last_answer_pos + len("Answer:") :].strip()
            matches = [choice for choice in all_choices if choice in answer_str]
            if len(matches) == 1:
                return matches[0], "answer_suffix"
        for char in [",", ".", "!", "?", ";", ":", "'"]:
            response = response.strip(char)
        response = " " + response + " "
    else:
        response = ""

    index_answer = True
    answer_with_bracket = False
    candidates: list[str] = []
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            answer_with_bracket = True
    method = "parenthesized"
    if not candidates:
        for choice in all_choices:
            if f"{choice} " in response:
                candidates.append(choice)
        method = "letter"
    if not candidates:
        for choice in all_choices:
            if f"{choice}." in response:
                candidates.append(choice)
        method = "letter_period"
    if not candidates and len(response.split()) > 5:
        for index, answer in index2ans.items():
            if answer.lower() in response.lower():
                candidates.append(index)
                index_answer = False
        method = "option_text"
    if not candidates:
        return rng.choice(all_choices), "random_fallback"
    if len(candidates) == 1:
        return candidates[0], method
    if index_answer and answer_with_bracket:
        positions = [response.rfind(f"({candidate})") for candidate in candidates]
    elif index_answer:
        positions = [response.rfind(f" {candidate} ") for candidate in candidates]
    else:
        positions = [
            response.lower().rfind(index2ans[candidate].lower()) for candidate in candidates
        ]
    best = max(range(len(positions)), key=positions.__getitem__)
    return candidates[best], method


def parse_multi_choice_response(
    response: Any,
    all_choices: list[str],
    index2ans: dict[str, str],
    rng: random.Random,
) -> str:
    return parse_multi_choice_response_with_method(
        response, all_choices, index2ans, rng
    )[0]


def _metric(flags: Iterable[bool]) -> dict[str, Any]:
    values = list(flags)
    correct = sum(values)
    return {
        "accuracy": correct / len(values) if values else None,
        "correct": correct,
        "total": len(values),
    }


def _ids_sha256(ids: Iterable[str]) -> str:
    canonical = json.dumps(
        sorted(str(sample_id) for sample_id in ids),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def calculate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "overall": _metric(bool(row["correct"]) for row in results)
    }
    fields = ["domain", "subject", "source_split", "option_count"]
    for optional in ("topic_difficulty", "img_type"):
        if any(row.get(optional) is not None for row in results):
            fields.append(optional)
    for field in fields:
        groups: defaultdict[str, list[bool]] = defaultdict(list)
        for row in results:
            groups[str(row.get(field, "unknown"))].append(bool(row["correct"]))
        metrics[field] = {name: _metric(flags) for name, flags in sorted(groups.items())}
    metrics["extraction_method"] = dict(
        sorted(Counter(str(row["extraction_method"]) for row in results).items())
    )
    return metrics


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_image_payload(payload: Any, label: str) -> None:
    raw = payload.get("bytes") if isinstance(payload, dict) else None
    if not raw:
        raise ValueError(f"{label} has no embedded bytes")
    with Image.open(io.BytesIO(raw)) as image:
        image.verify()


def validate_setting(
    data_root: Path, setting: str, *, verify_sha256: bool, verify_images: bool
) -> tuple[dict[str, Any], dict[str, str]]:
    paths = parquet_paths(data_root, setting)
    file_records: list[dict[str, Any]] = []
    schemas: set[str] = set()
    ids: set[str] = set()
    subjects: Counter[str] = Counter()
    source_splits: Counter[str] = Counter()
    option_counts: Counter[int] = Counter()
    image_counts: Counter[int] = Counter()
    answers: Counter[str] = Counter()
    correct_option_text: dict[str, str] = {}
    total_image_payloads = 0
    row_count = 0
    for path in paths:
        relative = f"{setting}/{path.name}"
        expected = EXPECTED_FILES[relative]
        size = path.stat().st_size
        if size != expected["size"]:
            raise ValueError(
                f"Size mismatch for {path}: expected {expected['size']}, got {size}"
            )
        checksum = _sha256(path) if verify_sha256 else None
        if checksum is not None and checksum != expected["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {path}: expected {expected['sha256']}, got {checksum}"
            )
        parquet_file = pq.ParquetFile(path)
        schemas.add(str(parquet_file.schema_arrow))
        file_records.append(
            {
                "path": str(path.relative_to(data_root)),
                "size": size,
                "sha256": checksum or expected["sha256"],
                "sha256_verified": verify_sha256,
                "rows": parquet_file.metadata.num_rows,
            }
        )
        for batch in parquet_file.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                row_count += 1
                sample_id = str(row["id"])
                if sample_id in ids:
                    raise ValueError(f"Duplicate MMMU-Pro id in {setting}: {sample_id}")
                ids.add(sample_id)
                options = _parse_options(row["options"], sample_id)
                answer = str(row["answer"])
                answer_index = ord(answer) - ord("A")
                if answer_index < 0 or answer_index >= len(options):
                    raise ValueError(f"Invalid answer {answer!r} for id={sample_id}")
                correct_option_text[sample_id] = options[answer_index]
                subjects[str(row["subject"])] += 1
                source_splits[sample_id.split("_", 1)[0]] += 1
                option_counts[len(options)] += 1
                answers[answer] += 1
                fields = ["image"] if setting == "vision" else [
                    f"image_{index}" for index in range(1, 8)
                ]
                count = 0
                for field in fields:
                    payload = row.get(field)
                    if payload is None:
                        continue
                    count += 1
                    if verify_images:
                        _verify_image_payload(payload, f"{setting}:{sample_id}:{field}")
                if count == 0:
                    raise ValueError(f"MMMU-Pro {setting} id={sample_id} has no image")
                image_counts[count] += 1
                total_image_payloads += count
    if len(schemas) != 1:
        raise ValueError(f"MMMU-Pro {setting} Parquet shards have differing schemas")

    if row_count != EXPECTED_COUNT or len(ids) != EXPECTED_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COUNT} unique MMMU-Pro {setting} rows, "
            f"got rows={row_count}, ids={len(ids)}"
        )
    if set(subjects) != set(SUBJECT_TO_DOMAIN):
        raise ValueError(f"MMMU-Pro {setting} does not cover the expected 30 subjects")
    record = {
        "upstream_name": SETTING_UPSTREAM_NAMES[setting],
        "split": "test",
        "rows": row_count,
        "unique_ids": len(ids),
        "subject_count": len(subjects),
        "subjects": dict(sorted(subjects.items())),
        "source_id_prefixes": dict(sorted(source_splits.items())),
        "option_counts": {str(key): value for key, value in sorted(option_counts.items())},
        "answer_counts": dict(sorted(answers.items())),
        "image_counts_per_sample": {
            str(key): value for key, value in sorted(image_counts.items())
        },
        "embedded_image_payloads": total_image_payloads,
        "images_verified": verify_images,
        "files": file_records,
    }
    return record, correct_option_text


def run_validation(args: argparse.Namespace) -> None:
    data_root = args.data_root.resolve()
    settings = list(SETTING_DIRECTORIES) if args.setting == "all" else [args.setting]
    manifest: dict[str, Any] = {
        "benchmark": "MMMU-Pro",
        "dataset_id": "MMMU/MMMU_Pro",
        "dataset_revision": MMMU_PRO_DATA_REVISION,
        "evaluator_repository": "MMMU-Benchmark/MMMU",
        "evaluator_revision": MMMU_PRO_EVALUATOR_REVISION,
        "settings": {},
    }
    option_texts: dict[str, dict[str, str]] = {}
    for setting in settings:
        print(f"Validating MMMU-Pro {setting} ...")
        record, correct = validate_setting(
            data_root,
            setting,
            verify_sha256=args.verify_sha256,
            verify_images=args.verify_images,
        )
        manifest["settings"][setting] = record
        option_texts[setting] = correct

    if len(settings) > 1:
        id_sets = {setting: set(values) for setting, values in option_texts.items()}
        reference_ids = id_sets[settings[0]]
        same_ids = all(ids == reference_ids for ids in id_sets.values())
        if not same_ids:
            raise ValueError("MMMU-Pro settings do not contain the same IDs")
        reference = option_texts["standard_10"]
        mismatches = {
            setting: sum(reference[sample_id] != values[sample_id] for sample_id in reference)
            for setting, values in option_texts.items()
        }
        manifest["cross_setting"] = {
            "same_ids": True,
            "exact_correct_answer_text_mismatches_vs_standard_10": mismatches,
            "note": (
                "The three standard_4 mismatches are notation-only formatting changes "
                "in the published data; each setting is scored against its own answer label."
            ),
        }
    manifest["validation"] = {
        "sha256_verified": args.verify_sha256,
        "all_images_verified_with_pillow": args.verify_images,
    }
    atomic_write_json(args.output, manifest)
    print(f"Saved MMMU-Pro manifest to {args.output}")


def run_scoring(args: argparse.Namespace) -> None:
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("MMMU-Pro predictions must be a non-empty JSON array")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Score output exists; use --overwrite: {args.output}")
    inference_metadata = prediction_run_metadata(args.predictions)
    if inference_metadata is not None:
        if inference_metadata.get("benchmark") != "MMMU-Pro":
            raise ValueError(
                f"Prediction metadata benchmark is {inference_metadata.get('benchmark')!r}, "
                "not 'MMMU-Pro'"
            )
        inferred_protocol = inference_metadata.get("protocol") or {}
        inferred_setting = inferred_protocol.get("setting")
        if inferred_setting is not None and inferred_setting != args.setting:
            raise ValueError(
                f"Prediction metadata setting is {inferred_setting}, not {args.setting}"
            )
        inferred_prompt_mode = inferred_protocol.get("prompt_mode")
        if inferred_prompt_mode is not None and inferred_prompt_mode != args.prompt_mode:
            raise ValueError(
                f"Prediction metadata prompt mode is {inferred_prompt_mode}, "
                f"not {args.prompt_mode}"
            )
    row_settings = {str(row["setting"]) for row in predictions if row.get("setting") is not None}
    if row_settings and row_settings != {args.setting}:
        raise ValueError(
            f"Prediction rows were generated for settings {sorted(row_settings)}, not {args.setting}"
        )
    data_root = args.data_root.resolve()
    examples = load_examples(data_root, args.setting, include_images=False)
    ground_truth = {example["id"]: example for example in examples}
    prediction_ids = [str(row.get("id")) for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("MMMU-Pro predictions contain duplicate ids")
    unknown = set(prediction_ids) - set(ground_truth)
    if unknown:
        raise ValueError(f"MMMU-Pro predictions contain unknown ids: {sorted(unknown)[:5]}")

    rng = random.Random(args.fallback_seed)
    scored: list[dict[str, Any]] = []
    for original in predictions:
        example = ground_truth[str(original["id"])]
        _prompt, all_choices, index2ans = build_prompt(
            example, args.setting, args.prompt_mode
        )
        row = _prediction_row(
            example, original.get("response", ""), all_choices, index2ans
        )
        extraction, method = parse_multi_choice_response_with_method(
            row["response"], all_choices, index2ans, rng
        )
        row["extraction"] = extraction
        row["extraction_method"] = method
        row["correct"] = extraction == row["answer"]
        scored.append(row)

    atomic_write_json(args.output, scored)
    metrics = calculate_metrics(scored)
    ids_sha256 = _ids_sha256(prediction_ids)
    complete = (
        len(scored) == EXPECTED_COUNT
        and set(prediction_ids) == set(ground_truth)
        and ids_sha256 == EXPECTED_IDS_SHA256
    )
    metrics["id_coverage"] = {
        "count": len(prediction_ids),
        "expected_count": EXPECTED_COUNT,
        "complete": complete,
        "matches_official_ids": ids_sha256 == EXPECTED_IDS_SHA256,
        "ids_sha256": ids_sha256,
        "canonicalization": "SHA-256 of sorted ID strings encoded as compact JSON UTF-8",
    }
    metrics["evaluation_protocol"] = {
        "benchmark": "MMMU-Pro",
        "dataset_id": "MMMU/MMMU_Pro",
        "split": "test",
        "setting": args.setting,
        "upstream_setting": SETTING_UPSTREAM_NAMES[args.setting],
        "prompt_mode": args.prompt_mode,
        "official_setting_comparable": complete,
        "official_dataset_complete": complete,
        "requires_llm_judge": False,
        "parser": "pinned official MMMU-Pro parser",
        "unparseable_fallback": "seeded random choice",
        "fallback_seed": args.fallback_seed,
        "data_revision": MMMU_PRO_DATA_REVISION,
        "evaluator_revision": MMMU_PRO_EVALUATOR_REVISION,
    }
    metrics["inference_run"] = inference_metadata
    atomic_write_json(args.metrics, metrics)
    overall = metrics["overall"]
    print(
        f"MMMU-Pro {args.setting} accuracy: {overall['accuracy'] * 100:.2f}% "
        f"({overall['correct']}/{overall['total']})"
    )


def _validated_aggregate_input(
    path: Path, setting: str, prompt_mode: str
) -> dict[str, Any]:
    report = read_json(path)
    if not isinstance(report, dict):
        raise ValueError(f"MMMU-Pro {setting} metrics must be a JSON object: {path}")

    overall = report.get("overall")
    if not isinstance(overall, dict):
        raise ValueError(f"MMMU-Pro {setting} metrics are missing overall: {path}")
    total = overall.get("total")
    correct = overall.get("correct")
    accuracy = overall.get("accuracy")
    if total != EXPECTED_COUNT:
        raise ValueError(
            f"MMMU-Pro {setting} metrics must contain {EXPECTED_COUNT} rows, got {total!r}"
        )
    if (
        isinstance(correct, bool)
        or not isinstance(correct, int)
        or not 0 <= correct <= EXPECTED_COUNT
    ):
        raise ValueError(f"MMMU-Pro {setting} metrics have invalid correct={correct!r}")
    if (
        isinstance(accuracy, bool)
        or not isinstance(accuracy, (int, float))
        or not 0.0 <= float(accuracy) <= 1.0
        or abs(float(accuracy) - correct / EXPECTED_COUNT) > 1e-12
    ):
        raise ValueError(
            f"MMMU-Pro {setting} metrics have inconsistent accuracy={accuracy!r}"
        )

    protocol = report.get("evaluation_protocol")
    if not isinstance(protocol, dict):
        raise ValueError(f"MMMU-Pro {setting} metrics are missing evaluation_protocol")
    expected_protocol = {
        "benchmark": "MMMU-Pro",
        "dataset_id": "MMMU/MMMU_Pro",
        "split": "test",
        "setting": setting,
        "prompt_mode": prompt_mode,
        "data_revision": MMMU_PRO_DATA_REVISION,
        "evaluator_revision": MMMU_PRO_EVALUATOR_REVISION,
    }
    for field, expected in expected_protocol.items():
        if protocol.get(field) != expected:
            raise ValueError(
                f"MMMU-Pro {setting} metrics {field} is {protocol.get(field)!r}, "
                f"expected {expected!r}"
            )
    if protocol.get("official_setting_comparable") is not True:
        raise ValueError(
            f"MMMU-Pro {setting} metrics are not complete official-setting results"
        )
    if protocol.get("official_dataset_complete") is not True:
        raise ValueError(f"MMMU-Pro {setting} metrics do not cover the full dataset")
    if "official_comparable" in protocol:
        raise ValueError(
            f"MMMU-Pro {setting} metrics use the obsolete single-setting "
            "official_comparable field; rescore them"
        )

    coverage = report.get("id_coverage")
    if not isinstance(coverage, dict):
        raise ValueError(f"MMMU-Pro {setting} metrics are missing id_coverage")
    if (
        coverage.get("count") != EXPECTED_COUNT
        or coverage.get("expected_count") != EXPECTED_COUNT
        or coverage.get("complete") is not True
        or coverage.get("matches_official_ids") is not True
    ):
        raise ValueError(f"MMMU-Pro {setting} metrics have incomplete ID coverage")
    ids_sha256 = coverage.get("ids_sha256")
    if not isinstance(ids_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", ids_sha256) is None:
        raise ValueError(f"MMMU-Pro {setting} metrics have an invalid IDs digest")
    if ids_sha256 != EXPECTED_IDS_SHA256:
        raise ValueError(
            f"MMMU-Pro {setting} metrics do not match the official ID coverage"
        )

    inference_run = report.get("inference_run")
    if not isinstance(inference_run, dict):
        raise ValueError(
            f"MMMU-Pro {setting} metrics lack inference metadata needed to verify checkpoint"
        )
    if inference_run.get("benchmark") != "MMMU-Pro":
        raise ValueError(f"MMMU-Pro {setting} inference metadata has the wrong benchmark")
    model_path = inference_run.get("model_path")
    if not isinstance(model_path, str) or not model_path:
        raise ValueError(f"MMMU-Pro {setting} inference metadata lacks model_path")
    inference_protocol = inference_run.get("protocol")
    if not isinstance(inference_protocol, dict):
        raise ValueError(f"MMMU-Pro {setting} inference metadata lacks protocol")
    expected_inference_protocol = {
        "setting": setting,
        "prompt_mode": prompt_mode,
        "data_revision": MMMU_PRO_DATA_REVISION,
    }
    for field, expected in expected_inference_protocol.items():
        if inference_protocol.get(field) != expected:
            raise ValueError(
                f"MMMU-Pro {setting} inference {field} is "
                f"{inference_protocol.get(field)!r}, expected {expected!r}"
            )
    sampling = inference_run.get("sampling")
    if not isinstance(sampling, dict):
        raise ValueError(f"MMMU-Pro {setting} inference metadata lacks sampling profile")
    return report


def run_aggregation(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Aggregate output exists; use --overwrite: {args.output}")

    inputs = {
        "standard_10": args.standard_10_metrics,
        "vision": args.vision_metrics,
    }
    reports = {
        setting: _validated_aggregate_input(path, setting, args.prompt_mode)
        for setting, path in inputs.items()
    }
    standard = reports["standard_10"]
    vision = reports["vision"]
    standard_digest = standard["id_coverage"]["ids_sha256"]
    vision_digest = vision["id_coverage"]["ids_sha256"]
    if standard_digest != vision_digest:
        raise ValueError(
            "MMMU-Pro standard_10 and vision metrics do not cover the same IDs"
        )

    standard_run = standard["inference_run"]
    vision_run = vision["inference_run"]
    checkpoint = standard_run["model_path"]
    if vision_run["model_path"] != checkpoint:
        raise ValueError(
            "MMMU-Pro standard_10 and vision metrics were generated by different checkpoints"
        )
    if standard_run["sampling"] != vision_run["sampling"]:
        raise ValueError(
            "MMMU-Pro standard_10 and vision metrics use different sampling profiles"
        )
    if args.checkpoint is not None:
        expected_checkpoint = str(args.checkpoint.resolve())
        if checkpoint != expected_checkpoint:
            raise ValueError(
                f"MMMU-Pro metrics checkpoint is {checkpoint!r}, "
                f"expected {expected_checkpoint!r}"
            )

    setting_summaries = {
        setting: {
            **report["overall"],
            "metrics_path": str(inputs[setting].resolve()),
        }
        for setting, report in reports.items()
    }
    headline_accuracy = sum(
        float(summary["accuracy"]) for summary in setting_summaries.values()
    ) / len(setting_summaries)
    aggregate = {
        "benchmark": "MMMU-Pro",
        "headline": {
            "accuracy": headline_accuracy,
            "aggregation": "arithmetic_mean_of_setting_accuracies",
            "included_settings": ["standard_10", "vision"],
            "excluded_settings": ["standard_4"],
        },
        "settings": setting_summaries,
        "id_coverage": {
            "count_per_setting": EXPECTED_COUNT,
            "same_ids": True,
            "ids_sha256": standard_digest,
        },
        "evaluation_protocol": {
            "benchmark": "MMMU-Pro",
            "dataset_id": "MMMU/MMMU_Pro",
            "split": "test",
            "prompt_mode": args.prompt_mode,
            "official_comparable": True,
            "required_settings": ["standard_10", "vision"],
            "standard_4_included": False,
            "data_revision": MMMU_PRO_DATA_REVISION,
            "evaluator_revision": MMMU_PRO_EVALUATOR_REVISION,
        },
        "inference_run": {
            "model_path": checkpoint,
            "sampling": standard_run["sampling"],
        },
    }
    atomic_write_json(args.output, aggregate)
    print(
        f"MMMU-Pro headline accuracy: {headline_accuracy * 100:.2f}% "
        f"(mean of standard_10 and vision; saved to {args.output})"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = MMMUProArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate MMMU-Pro predictions with vLLM")
    add_vllm_arguments(infer)
    infer.add_argument(
        "--data-root", type=Path, default=DEFAULT_DATA_ROOT
    )
    infer.add_argument(
        "--setting", choices=tuple(SETTING_DIRECTORIES), default="standard_10"
    )
    infer.add_argument("--prompt-mode", choices=("direct", "cot"), default="cot")
    infer.set_defaults(
        func=run_inference,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        max_tokens=8192,
        max_images_per_prompt=40,
    )

    score = subparsers.add_parser("score", help="Parse and score MMMU-Pro responses")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument(
        "--setting", choices=tuple(SETTING_DIRECTORIES), default="standard_10"
    )
    score.add_argument("--prompt-mode", choices=("direct", "cot"), default="cot")
    score.add_argument("--fallback-seed", type=int, default=42)
    score.add_argument("--overwrite", action="store_true")
    score.set_defaults(func=run_scoring)

    aggregate = subparsers.add_parser(
        "aggregate",
        help="Build the official headline from complete standard_10 and vision metrics",
    )
    aggregate.add_argument("--standard-10-metrics", type=Path, required=True)
    aggregate.add_argument("--vision-metrics", type=Path, required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.add_argument("--prompt-mode", choices=("direct", "cot"), required=True)
    aggregate.add_argument(
        "--checkpoint",
        type=Path,
        help="Optionally require both metrics to match this checkpoint path",
    )
    aggregate.add_argument("--overwrite", action="store_true")
    aggregate.set_defaults(func=run_aggregation)

    validate = subparsers.add_parser(
        "validate", help="Validate local MMMU-Pro shards and write a manifest"
    )
    validate.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    validate.add_argument(
        "--setting", choices=("all", *SETTING_DIRECTORIES), default="all"
    )
    validate.add_argument(
        "--output", type=Path, default=DEFAULT_DATA_ROOT / "manifest.json"
    )
    validate.add_argument("--verify-sha256", action="store_true")
    validate.add_argument("--verify-images", action="store_true")
    validate.set_defaults(func=run_validation)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
