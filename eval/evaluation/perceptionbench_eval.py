#!/usr/bin/env python3
"""Local-vLLM inference and GPT-5.2 Azure judging for PerceptionBench.

The released benchmark has 3,000 open-ended questions. This workspace keeps the
official teacher-grading prompt but, as requested, evaluates it with a GPT-5.2
Azure judge. The optional strict scorer is only a cheap diagnostic.

Upstream reference: https://github.com/MoonshotAI/PerceptionBench
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as futures
import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from eval_common import (
    JudgeClient,
    VLLMChatGenerator,
    add_judge_arguments,
    add_vllm_arguments,
    append_jsonl,
    atomic_write_json,
    inference_run_metadata,
    judge_metadata,
    prediction_run_metadata,
    read_json,
    read_jsonl_tolerant,
    validate_output_policy,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "PerceptionBench"
DEFAULT_DATA_FILE = DEFAULT_DATA_ROOT / "PerceptionBench.jsonl"
DEFAULT_JUDGE_PROMPT = DEFAULT_DATA_ROOT / "judge_prompt.txt"
DATASET_REVISION = "6ba8c3135c7675ad6a5c141536a86b9460c70960"
EVALUATOR_REVISION = "ba032c06e9b6ee3679171ff6ba643b7a0cfebe2e"
DATASET_SHA256 = "f84afb46c3c150b572481ca34b351d6afb1c31b98fef0c0c46d7659333573c47"
JUDGE_PROMPT_SHA256 = "3736ab84d90d96a0344a25bf96a1d9ac2a0672656bbc1eeb01176f20cd3d6397"
REFERENCE_JUDGE_MODEL = "gpt-5.2-2025-12-11"
REFERENCE_JUDGE_ENDPOINT = "https://aidp.bytedance.net/api/modelhub/online/v2/crawl"
EXPECTED_COUNT = 3000
IMAGE_PLACEHOLDER = re.compile(r"<\|image_(\d+)\|>")
IMAGE_DATA_URI = re.compile(r"^data:(image/[^;,]+);base64,(.+)$", flags=re.DOTALL)


def resolve_data_file(data_root: Path, data_file: Path | None = None) -> Path:
    path = data_file.resolve() if data_file else data_root.resolve() / "PerceptionBench.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            f"PerceptionBench data file does not exist: {path}. "
            f"Run {data_root.resolve() / 'download_data.sh'} first."
        )
    return path


def iter_examples(path: Path) -> Iterator[dict[str, Any]]:
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
            if not isinstance(example, dict):
                raise ValueError(f"Line {line_number} of {path} is not a JSON object")
            if "index" not in example:
                raise ValueError(f"Missing index on line {line_number} of {path}")
            sample_id = str(example["index"])
            if sample_id in seen:
                raise ValueError(f"Duplicate PerceptionBench index: {sample_id}")
            seen.add(sample_id)
            if not isinstance(example.get("problem"), str):
                raise ValueError(f"Invalid problem for index={sample_id}")
            reference = example.get("answer")
            if isinstance(reference, dict):
                reference = reference.get("answer")
            if reference is None or not str(reference).strip():
                raise ValueError(f"Missing answer for index={sample_id}")
            if not isinstance(example.get("error_category"), str):
                raise ValueError(f"Missing error_category for index={sample_id}")
            if not isinstance(example.get("source_bmk"), str):
                raise ValueError(f"Missing source_bmk for index={sample_id}")
            images = example.get("image")
            if not isinstance(images, list) or not images:
                raise ValueError(f"PerceptionBench index={sample_id} has no image list")
            for image_index, image in enumerate(images, 1):
                if not isinstance(image, str) or not image.startswith("data:image/"):
                    raise ValueError(
                        f"Invalid image data URI for index={sample_id}, image={image_index}"
                    )
            yield example


def load_examples(
    data_root: Path = DEFAULT_DATA_ROOT, data_file: Path | None = None
) -> list[dict[str, Any]]:
    """Load examples for tests/tools; inference itself streams the large JSONL."""
    return list(iter_examples(resolve_data_file(data_root, data_file)))


def build_content(example: dict[str, Any]) -> list[dict[str, Any]]:
    """Reproduce the official question/image interleaving exactly."""
    images = example.get("image") or []
    problem = str(example.get("problem", "") or "")
    content: list[dict[str, Any]] = []
    last = 0
    used: set[int] = set()
    for match in IMAGE_PLACEHOLDER.finditer(problem):
        number = int(match.group(1))
        if 1 <= number <= len(images):
            used.add(number - 1)
            segment = problem[last : match.start()]
            if segment:
                content.append({"type": "text", "text": segment})
            content.append({"type": "image_url", "url": images[number - 1]})
            last = match.end()
    if problem[last:]:
        content.append({"type": "text", "text": problem[last:]})
    for image_index, image in enumerate(images):
        if image_index not in used:
            content.append({"type": "image_url", "url": image})
    return content


def _prediction_row(example: dict[str, Any], prediction: str) -> dict[str, Any]:
    return {
        "index": example["index"],
        "error_category": example.get("error_category"),
        "source_bmk": example.get("source_bmk"),
        "prediction": prediction,
    }


def _selected(position: int, start: int, maximum: int) -> bool:
    if position < start:
        return False
    return maximum <= 0 or position < start + maximum


def run_inference(args: argparse.Namespace) -> None:
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    data_file = resolve_data_file(args.data_root, args.data_file)
    partial = validate_output_policy(args.output, args.resume, args.overwrite)

    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("PerceptionBench prediction JSON must be an array")
        completed.update({str(row["index"]): row for row in final})
    if args.resume:
        for row in read_jsonl_tolerant(partial):
            completed[str(row["index"])] = row

    generator: VLLMChatGenerator | None = None
    batch: list[dict[str, Any]] = []
    selected_ids: list[str] = []

    def flush() -> None:
        nonlocal generator
        if not batch:
            return
        if generator is None:
            generator = VLLMChatGenerator(args)
        requests = [
            {
                "prompt": "",
                "content": build_content(example),
                "system": example.get("system"),
            }
            for example in batch
        ]
        responses = generator.generate(requests)
        rows = []
        for example, response in zip(batch, responses, strict=True):
            row = _prediction_row(example, response)
            completed[str(example["index"])] = row
            rows.append(row)
        append_jsonl(partial, rows)
        batch.clear()

    for position, example in enumerate(iter_examples(data_file)):
        if args.max_samples > 0 and position >= args.start_index + args.max_samples:
            break
        if not _selected(position, args.start_index, args.max_samples):
            continue
        sample_id = str(example["index"])
        selected_ids.append(sample_id)
        if sample_id in completed:
            continue
        batch.append(example)
        if len(batch) >= args.batch_size:
            flush()
    flush()

    foreign = set(completed) - set(selected_ids)
    if foreign:
        raise ValueError(
            "Resume file contains indices outside this selected run: "
            f"{sorted(foreign)[:5]}"
        )
    ordered = [completed[sample_id] for sample_id in selected_ids]
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    metadata = inference_run_metadata(
        args,
        benchmark="PerceptionBench",
        protocol={
            "split": "released benchmark",
            "prompt": "official problem text and image-placeholder interleaving",
            "data_file": str(data_file),
            "data_revision": DATASET_REVISION,
            "evaluator_revision": EVALUATOR_REVISION,
            "selected_count": len(selected_ids),
            "start_index": args.start_index,
            "official_prompt_equivalent": True,
            "generation_backend": "local vLLM",
            "official_evaluator_backend": "OpenAI-compatible API",
        },
    )
    atomic_write_json(Path(str(args.output) + ".run.json"), metadata)
    print(
        f"PerceptionBench: total={len(selected_ids)} completed={len(ordered)}; "
        f"saved predictions to {args.output}"
    )


def normalize_escape(value: str) -> str:
    whitelist = " 0123456789-"
    value = re.sub(rf"\\+[{whitelist}]", r"\\\\" + " ", value)
    value = re.sub(rf"\\+(?![{whitelist}])", r"\\", value)
    return re.sub(r"\\+n", "\n", value)


def load_judge_template(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Official PerceptionBench judge prompt not found: {path}")
    return path.read_text(encoding="utf-8")


def build_judge_prompt(
    template: str, question: str, prediction: str, reference: Any
) -> str:
    if isinstance(reference, dict):
        reference = reference.get("answer")
    reference_text = str(reference if reference is not None else "").strip()
    return (
        template.replace("{problem}", normalize_escape(str(question)).strip())
        .replace("{reference_answer}", normalize_escape(reference_text).strip())
        .replace("{assistant_answer}", normalize_escape(str(prediction)).strip())
    )


def decode_judge(response: str) -> tuple[int, str]:
    response = str(response).strip()
    if "[reason]" not in response or "[judge]" not in response:
        return 0, "No [reason] or [judge] in output"
    reason = response.split("[judge]")[0].split("[reason]")[-1].strip()
    verdict = response.split("[judge]")[-1].strip()
    return int("true" in verdict.lower()), reason[:200]


def is_failed(prediction: Any) -> bool:
    return prediction is None or (
        isinstance(prediction, str)
        and (not prediction.strip() or prediction.startswith("[error]"))
    )


def strict_score(prediction: Any, reference: Any) -> tuple[int, str]:
    if isinstance(reference, dict):
        reference = reference.get("answer")
    predicted = str(prediction if prediction is not None else "").strip().casefold()
    expected = str(reference if reference is not None else "").strip().casefold()
    correct = int(bool(predicted) and predicted == expected)
    return correct, "case-insensitive exact match"


def verify_image_data_uri(uri: str) -> tuple[str, int, str]:
    from PIL import Image

    match = IMAGE_DATA_URI.fullmatch(uri)
    if match is None:
        raise ValueError("Image is not a base64 data URI")
    media_type, payload = match.groups()
    raw = base64.b64decode(payload, validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        image.verify()
        image_format = str(image.format or "unknown").lower()
    return media_type, len(raw), image_format


def _metric(flags: Iterable[int]) -> dict[str, Any]:
    values = list(flags)
    correct = sum(values)
    return {
        "accuracy": correct / len(values) if values else None,
        "correct": correct,
        "total": len(values),
    }


def calculate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "overall": _metric(int(row["judge_result"]) for row in results)
    }
    for field in ("error_category", "source_bmk"):
        groups: defaultdict[str, list[int]] = defaultdict(list)
        for row in results:
            groups[str(row.get(field) or "?")].append(int(row["judge_result"]))
        metrics[field] = {
            name: _metric(values) for name, values in sorted(groups.items())
        }
    return metrics


def _load_ground_truth(path: Path) -> dict[str, dict[str, Any]]:
    ground_truth: dict[str, dict[str, Any]] = {}
    for example in iter_examples(path):
        ground_truth[str(example["index"])] = {
            "index": example["index"],
            "problem": example["problem"],
            "answer": example.get("answer"),
            "error_category": example.get("error_category"),
            "source_bmk": example.get("source_bmk"),
        }
    return ground_truth


def run_scoring(args: argparse.Namespace) -> None:
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if args.save_every <= 0:
        raise ValueError("--save-every must be positive")
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("PerceptionBench predictions must be a non-empty JSON array")
    prediction_ids = [str(row["index"]) for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("PerceptionBench predictions contain duplicate indices")

    data_file = resolve_data_file(args.data_root, args.data_file)
    ground_truth = _load_ground_truth(data_file)
    unknown = set(prediction_ids) - set(ground_truth)
    if unknown:
        raise ValueError(f"Predictions contain unknown indices: {sorted(unknown)[:5]}")

    judge = JudgeClient(args) if args.scoring_mode == "gpt52_azure_judge" else None
    template = load_judge_template(args.judge_prompt) if judge else ""
    scored: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        existing = read_json(args.output)
        if not isinstance(existing, list):
            raise ValueError("Existing PerceptionBench score output must be an array")
        existing_ids = [str(row["index"]) for row in existing]
        if len(existing_ids) != len(set(existing_ids)):
            raise ValueError("Existing PerceptionBench score output has duplicate indices")
        scored = {str(row["index"]): row for row in existing}
    elif args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Score output exists; use --resume or --overwrite: {args.output}")
    foreign = set(scored) - set(prediction_ids)
    if foreign:
        raise ValueError(
            f"Resume score file contains indices outside predictions: {sorted(foreign)[:5]}"
        )

    pending: list[dict[str, Any]] = []
    for prediction_row in predictions:
        sample_id = str(prediction_row["index"])
        if args.resume and sample_id in scored and "judge_result" in scored[sample_id]:
            if scored[sample_id].get("prediction") != prediction_row.get("prediction"):
                raise ValueError(f"Prediction changed while resuming index={sample_id}")
            continue
        pending.append(prediction_row)

    def score_one(prediction_row: dict[str, Any]) -> dict[str, Any]:
        sample_id = str(prediction_row["index"])
        example = ground_truth[sample_id]
        prediction = prediction_row.get("prediction")
        if is_failed(prediction):
            score, reason = 0, "failed to obtain answer"
        elif judge is None:
            score, reason = strict_score(prediction, example.get("answer"))
        else:
            try:
                response = judge.complete(
                    build_judge_prompt(
                        template,
                        example["problem"],
                        str(prediction),
                        example.get("answer"),
                    )
                )
                score, reason = decode_judge(response)
            except Exception as exc:
                score, reason = 0, f"judge error: {exc}"
        return {
            "index": example["index"],
            "error_category": example.get("error_category"),
            "source_bmk": example.get("source_bmk"),
            "prediction": prediction,
            "judge_result": int(score),
            "judge_reason": reason,
        }

    if judge is None:
        scored_rows: Iterable[dict[str, Any]] = map(score_one, pending)
        executor = None
    else:
        if args.judge_concurrency <= 0:
            raise ValueError("--judge-concurrency must be positive")
        executor = futures.ThreadPoolExecutor(max_workers=args.judge_concurrency)
        scored_rows = executor.map(score_one, pending)

    try:
        for ordinal, row in enumerate(scored_rows, 1):
            scored[str(row["index"])] = row
            if ordinal % args.save_every == 0:
                atomic_write_json(
                    args.output,
                    [scored[sample] for sample in prediction_ids if sample in scored],
                )
                print(f"Scored {len(scored)}/{len(predictions)} PerceptionBench items")
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    ordered = [scored[sample_id] for sample_id in prediction_ids]
    atomic_write_json(args.output, ordered)
    metrics = calculate_metrics(ordered)
    full_dataset = len(prediction_ids) == EXPECTED_COUNT and set(prediction_ids) == set(ground_truth)
    actual_data_sha256 = sha256_file(data_file) if full_dataset else None
    reference_judge_aligned = (
        judge is not None
        and args.judge_backend == "azure"
        and args.judge_model == REFERENCE_JUDGE_MODEL
        and args.judge_azure_endpoint == REFERENCE_JUDGE_ENDPOINT
        and args.judge_api_version == "2024-02-01"
        and args.judge_temperature is None
        and args.judge_max_tokens == 500
        and args.judge_retries == 3
        and args.judge_disable_proxy
        and args.judge_logid_header
        and sha256_file(args.judge_prompt) == JUDGE_PROMPT_SHA256
    )
    metrics["evaluation_protocol"] = {
        "benchmark": "PerceptionBench",
        "scoring_mode": args.scoring_mode,
        "official_comparable": False,
        "official_comparable_reason": (
            "The requested reference GPT-5.2 judge differs from the "
            "PerceptionBench leaderboard's GPT-oss-120B judge."
        ),
        "reference_judge_aligned": reference_judge_aligned,
        "configured_protocol_complete": (
            reference_judge_aligned
            and full_dataset
            and actual_data_sha256 == DATASET_SHA256
        ),
        "judge": judge_metadata(args) if judge else None,
        "judge_prompt": str(args.judge_prompt.resolve()) if judge else None,
        "judge_prompt_sha256": sha256_file(args.judge_prompt) if judge else None,
        "judge_concurrency": args.judge_concurrency if judge else None,
        "full_released_dataset": full_dataset,
        "data_revision": DATASET_REVISION,
        "data_sha256": actual_data_sha256,
        "evaluator_revision": EVALUATOR_REVISION,
        "judge_reference": "workspace GPT-5.2 Azure judge configuration",
    }
    metrics["inference_run"] = prediction_run_metadata(args.predictions)
    atomic_write_json(args.metrics, metrics)
    overall = metrics["overall"]
    print(
        f"PerceptionBench accuracy: {overall['accuracy'] * 100:.2f}% "
        f"({overall['correct']}/{overall['total']})"
    )
    if judge is None:
        print("Note: strict mode is diagnostic only and is not leaderboard-equivalent.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(args: argparse.Namespace) -> None:
    data_file = resolve_data_file(args.data_root, args.data_file)
    categories: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    image_counts: Counter[int] = Counter()
    image_media_types: Counter[str] = Counter()
    decoded_formats: Counter[str] = Counter()
    decoded_image_bytes = 0
    indices: set[str] = set()
    for example in iter_examples(data_file):
        indices.add(str(example["index"]))
        categories[str(example.get("error_category") or "?")] += 1
        sources[str(example.get("source_bmk") or "?")] += 1
        image_counts[len(example["image"])] += 1
        for image_number, image in enumerate(example["image"], 1):
            media_type = image.split(";", 1)[0]
            image_media_types[media_type] += 1
            if args.verify_images:
                try:
                    verified_media_type, byte_count, image_format = verify_image_data_uri(image)
                except Exception as exc:
                    raise ValueError(
                        f"Invalid image for index={example['index']}, image={image_number}: {exc}"
                    ) from exc
                if f"data:{verified_media_type}" != media_type:
                    raise ValueError(
                        f"Image media type changed during validation for index={example['index']}"
                    )
                decoded_formats[image_format] += 1
                decoded_image_bytes += byte_count
    if len(indices) != EXPECTED_COUNT:
        raise ValueError(f"Expected {EXPECTED_COUNT} examples, found {len(indices)}")
    if indices != {str(index) for index in range(EXPECTED_COUNT)}:
        raise ValueError("Expected PerceptionBench indices 0 through 2999")
    digest = sha256_file(data_file) if args.verify_sha256 else None
    if digest is not None and digest != DATASET_SHA256:
        raise ValueError(f"SHA-256 mismatch: expected {DATASET_SHA256}, got {digest}")
    manifest = {
        "dataset": "moonshotai/PerceptionBench",
        "source_url": "https://huggingface.co/datasets/moonshotai/PerceptionBench",
        "license": "CC BY-NC 4.0",
        "revision": DATASET_REVISION,
        "official_evaluator_revision": EVALUATOR_REVISION,
        "sha256": digest or DATASET_SHA256,
        "sha256_verified": bool(args.verify_sha256),
        "file": str(data_file),
        "file_size": data_file.stat().st_size,
        "examples": len(indices),
        "error_category": dict(sorted(categories.items())),
        "source_bmk": dict(sorted(sources.items())),
        "image_count": {str(key): value for key, value in sorted(image_counts.items())},
        "image_media_type": dict(sorted(image_media_types.items())),
        "total_images": sum(image_media_types.values()),
        "images_verified": bool(args.verify_images),
        "decoded_image_format": dict(sorted(decoded_formats.items())),
        "decoded_image_bytes": decoded_image_bytes if args.verify_images else None,
    }
    if args.output:
        atomic_write_json(args.output, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate predictions with local vLLM")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--data-file", type=Path)
    infer.set_defaults(
        func=run_inference,
        max_images_per_prompt=8,
        max_model_len=65536,
        max_tokens=32768,
    )

    score = subparsers.add_parser("score", help="Score predictions")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument("--data-file", type=Path)
    score.add_argument(
        "--scoring-mode",
        choices=("gpt52_azure_judge", "strict"),
        default="gpt52_azure_judge",
    )
    score.add_argument("--judge-prompt", type=Path, default=DEFAULT_JUDGE_PROMPT)
    score.add_argument("--save-every", type=int, default=10)
    score.add_argument("--judge-concurrency", type=int, default=1)
    score.add_argument("--resume", action="store_true")
    score.add_argument("--overwrite", action="store_true")
    add_judge_arguments(score)
    score.set_defaults(
        func=run_scoring,
        judge_backend=os.getenv("JUDGE_BACKEND", "azure"),
        judge_model=(
            os.getenv("JUDGE_MODEL")
            or os.getenv("JUDGE_MODEL_NAME")
            or REFERENCE_JUDGE_MODEL
        ),
        judge_azure_endpoint=(
            os.getenv("JUDGE_AZURE_ENDPOINT")
            or os.getenv("JUDGE_ENDPOINT")
            or REFERENCE_JUDGE_ENDPOINT
        ),
        judge_temperature=None,
        judge_max_tokens=500,
        judge_retries=3,
        judge_disable_proxy=True,
        judge_logid_header=True,
    )

    validate = subparsers.add_parser("validate", help="Validate the pinned local dataset")
    validate.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    validate.add_argument("--data-file", type=Path)
    validate.add_argument("--output", type=Path)
    validate.add_argument("--verify-sha256", action="store_true")
    validate.add_argument("--verify-images", action="store_true")
    validate.set_defaults(func=validate_dataset)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
