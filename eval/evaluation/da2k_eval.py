#!/usr/bin/env python3
"""Validate, run, and score the pinned DA-2K relative-depth release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont

from choice_eval_common import JSON_CHOICE_INSTRUCTION, extract_choice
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
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "DA-2K" / "data"
DEFAULT_MANIFEST = SCRIPT_DIR.parent / "DA-2K" / "manifest.json"

DATASET_NAME = "DA-2K"
DATASET_REPOSITORY = "depth-anything/DA-2K"
DATASET_REVISION = "528f83c26f02a6a7a11c5a036dfc9ee19907ebd9"
DATASET_LICENSE = "Apache-2.0"
ARCHIVE_FILENAME = "DA-2K.zip"
ARCHIVE_SIZE = 681_035_686
ARCHIVE_SHA256 = "ff0e48e7cc53273efd1312610e51f1ec87bea0b8a22daf37125fd81246592b81"

# The dataset card and paper describe DA-2K as 1K images / 2K pairs.  The
# immutable published archive above actually contains 1,033 annotated image
# paths and 2,068 annotations.  There is no published rule defining a 1,000 /
# 2,000 subset, so release-complete evaluation uses every released annotation.
ADVERTISED_IMAGES = 1_000
ADVERTISED_PAIRS = 2_000
EXPECTED_IMAGES = 1_033
EXPECTED_PAIRS = 2_068
EXPECTED_UNIQUE_IMAGE_CONTENTS = 1_032
EXPECTED_IMAGE_BYTES = 681_231_712
EXPECTED_ANNOTATIONS_SIZE = 204_342
ANNOTATIONS_SHA256 = "830d51c1145198593a0f59e19b0f3c3b53cea725deaf6494e25f9b3ab35320cb"
IMAGE_COLLECTION_SHA256 = "b98bf0f3ecf13cec0e046bfc78656a79bc324f4b6760f518ccd0ea17c37c1115"
EXPECTED_RELEASE_FILES = 1_037
EXPECTED_RELEASE_BYTES = 682_621_098
RELEASE_COLLECTION_SHA256 = "f06500b4444d8ea2df4f49e272c8379463a7a9d6f4efe82192cd9183b812debc"

SCENES = (
    "indoor",
    "outdoor",
    "non_real",
    "transparent_reflective",
    "adverse_style",
    "aerial",
    "underwater",
    "object",
)
EXPECTED_SCENE_IMAGES = {
    "adverse_style": 151,
    "aerial": 89,
    "indoor": 195,
    "non_real": 163,
    "object": 96,
    "outdoor": 155,
    "transparent_reflective": 117,
    "underwater": 67,
}
EXPECTED_SCENE_PAIRS = {
    "adverse_style": 328,
    "aerial": 194,
    "indoor": 420,
    "non_real": 303,
    "object": 148,
    "outdoor": 344,
    "transparent_reflective": 214,
    "underwater": 117,
}
EXPECTED_PAIRS_PER_IMAGE = {1: 328, 2: 375, 3: 330}
EXPECTED_IMAGE_FORMATS = {"jpeg": 1_030, "webp": 3}
EXPECTED_METADATA_FILES = frozenset(
    {"README.md", "visualize.py", "assets/DA-2K.png", "annotations.json"}
)

ASSIGNMENT_VERSION = "annotation-order-parity-v1"
MARKER_VERSION = "crosshair-red-A-blue-B-v1"
PROMPT = (
    "The image contains two marked crosshairs: A in red and B in blue. "
    "Which marked image point is physically closer to the camera? Judge the "
    "scene depth at the exact centers of the crosshairs. "
    + JSON_CHOICE_INSTRUCTION
)
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
PROFILE = "da2k-release2068-marked-ab-nonthinking-greedy"
OFFICIAL_COMPARABLE_REASON = (
    "The marked-point MLLM adaptation differs from the original DA-2K "
    "unmodified-image depth-estimator protocol."
)
CANONICAL_GENERATION_PROFILE = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "enable_thinking": False,
    "max_tokens": 16,
    "seed": 0,
    "max_model_len": 32_768,
    "max_images_per_prompt": 1,
    "min_pixels": 50_176,
    "max_pixels": 1_003_520,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_image_path(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError(f"Unsafe DA-2K image path: {value!r}")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
        or len(path.parts) < 3
        or path.parts[0] != "images"
        or path.parts[1] not in SCENES
    ):
        raise ValueError(f"Unsafe or unsupported DA-2K image path: {value!r}")
    return value


def _point(value: Any, *, image: str, field: str, width: int, height: int) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        raise ValueError(f"DA-2K {image} {field} must be an integer [h, w] pair")
    row, column = value
    if not (0 <= row < height and 0 <= column < width):
        raise ValueError(
            f"DA-2K {image} {field}={value!r} is outside image bounds "
            f"[0,{height}) x [0,{width})"
        )
    return row, column


def _example_id(image_path: str, pair_index: int) -> str:
    source = f"{image_path}\0{pair_index}".encode("utf-8")
    return hashlib.sha256(source).hexdigest()[:20]


def _annotations_path(data_root: Path) -> Path:
    path = data_root / "annotations.json"
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"DA-2K annotations are missing or unsafe: {path}")
    return path


def _check_release_tree(data_root: Path, image_paths: set[str]) -> None:
    expected = image_paths | set(EXPECTED_METADATA_FILES)
    actual: set[str] = set()
    for path in data_root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"DA-2K release must not contain symlinks: {path}")
        if path.is_file():
            actual.add(path.relative_to(data_root).as_posix())
    if actual != expected:
        missing = sorted(expected - actual)[:5]
        extra = sorted(actual - expected)[:5]
        raise ValueError(
            "DA-2K release file tree mismatch: "
            f"missing={missing!r}, extra={extra!r}, got={len(actual)}, expected={len(expected)}"
        )


def load_examples(
    data_root: Path,
    *,
    require_release: bool = True,
) -> list[dict[str, Any]]:
    """Load annotations in published JSON order and validate every source image."""

    root = data_root.resolve()
    annotations_path = _annotations_path(root)
    raw_bytes = annotations_path.read_bytes()
    if require_release:
        if len(raw_bytes) != EXPECTED_ANNOTATIONS_SIZE:
            raise ValueError("DA-2K annotations.json size does not match the pinned release")
        if hashlib.sha256(raw_bytes).hexdigest() != ANNOTATIONS_SHA256:
            raise ValueError("DA-2K annotations.json checksum does not match the pinned release")
    try:
        annotations = json.loads(raw_bytes)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid DA-2K annotations.json: {error}") from error
    if not isinstance(annotations, dict) or not annotations:
        raise ValueError("DA-2K annotations.json must be a non-empty JSON object")

    examples: list[dict[str, Any]] = []
    image_paths: set[str] = set()
    scene_images: Counter[str] = Counter()
    scene_pairs: Counter[str] = Counter()
    pairs_per_image: Counter[int] = Counter()
    identifiers: set[str] = set()
    global_pair_index = 0

    for image_value, pairs in annotations.items():
        image_relative = _safe_image_path(image_value)
        if image_relative in image_paths:
            raise ValueError(f"Duplicate DA-2K image key: {image_relative}")
        image_paths.add(image_relative)
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f"DA-2K {image_relative} must have a non-empty annotation list")
        image_path = root.joinpath(*PurePosixPath(image_relative).parts)
        if not image_path.is_file() or image_path.is_symlink():
            raise FileNotFoundError(f"DA-2K image is missing or unsafe: {image_path}")
        try:
            with Image.open(image_path) as image:
                width, height = image.size
                image.verify()
        except Exception as error:
            raise ValueError(f"DA-2K image cannot be decoded: {image_relative}: {error}") from error
        if width <= 0 or height <= 0:
            raise ValueError(f"DA-2K image has invalid dimensions: {image_relative}")

        scene = PurePosixPath(image_relative).parts[1]
        scene_images[scene] += 1
        scene_pairs[scene] += len(pairs)
        pairs_per_image[len(pairs)] += 1
        for pair_index, raw_pair in enumerate(pairs):
            if not isinstance(raw_pair, dict) or set(raw_pair) != {
                "point1",
                "point2",
                "closer_point",
            }:
                raise ValueError(
                    f"DA-2K {image_relative} pair {pair_index} schema must be exactly "
                    "point1, point2, closer_point"
                )
            if raw_pair["closer_point"] != "point1":
                raise ValueError(
                    f"DA-2K {image_relative} pair {pair_index} must declare point1 closer"
                )
            point1 = _point(
                raw_pair["point1"],
                image=image_relative,
                field="point1",
                width=width,
                height=height,
            )
            point2 = _point(
                raw_pair["point2"],
                image=image_relative,
                field="point2",
                width=width,
                height=height,
            )
            if point1 == point2:
                raise ValueError(f"DA-2K {image_relative} pair {pair_index} uses one point twice")

            # Alternate which visible label is attached to the always-closer
            # point1.  This is deterministic and exactly balanced on 2,068 rows.
            point1_label = "A" if global_pair_index % 2 == 0 else "B"
            answer = point1_label
            label_points = (
                {"A": point1, "B": point2}
                if point1_label == "A"
                else {"A": point2, "B": point1}
            )
            identifier = _example_id(image_relative, pair_index)
            if identifier in identifiers:
                raise ValueError(f"DA-2K generated duplicate example ID: {identifier}")
            identifiers.add(identifier)
            examples.append(
                {
                    "id": identifier,
                    "global_index": global_pair_index,
                    "pair_index": pair_index,
                    "scene": scene,
                    "image_relative": image_relative,
                    "image_path": image_path,
                    "label_points": label_points,
                    "answer": answer,
                }
            )
            global_pair_index += 1

    if require_release:
        checks = {
            "annotated images": (len(image_paths), EXPECTED_IMAGES),
            "point pairs": (len(examples), EXPECTED_PAIRS),
            "scene image counts": (dict(sorted(scene_images.items())), EXPECTED_SCENE_IMAGES),
            "scene pair counts": (dict(sorted(scene_pairs.items())), EXPECTED_SCENE_PAIRS),
            "annotations per image": (dict(sorted(pairs_per_image.items())), EXPECTED_PAIRS_PER_IMAGE),
        }
        failures = [
            f"{name}: got {actual!r}, expected {expected!r}"
            for name, (actual, expected) in checks.items()
            if actual != expected
        ]
        if failures:
            raise ValueError("Pinned DA-2K release mismatch: " + "; ".join(failures))
        if Counter(row["answer"] for row in examples) != {"A": 1_034, "B": 1_034}:
            raise ValueError("Pinned DA-2K A/B assignment is not balanced")
        _check_release_tree(root, image_paths)
    return examples


def select_examples(
    examples: list[dict[str, Any]], start_index: int, max_samples: int
) -> list[dict[str, Any]]:
    if start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if max_samples == 0 or max_samples < -1:
        raise ValueError("--max-samples must be -1 or a positive integer")
    selected = examples[start_index:]
    return selected if max_samples == -1 else selected[:max_samples]


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _draw_marker(
    draw: ImageDraw.ImageDraw,
    *,
    point: tuple[int, int],
    label: str,
    color: tuple[int, int, int],
    width: int,
    height: int,
    radius: int,
) -> None:
    row, column = point
    line_width = max(3, radius // 4)
    outline_width = line_width + max(2, line_width // 2)
    bounds = (column - radius, row - radius, column + radius, row + radius)
    draw.ellipse(bounds, outline=(255, 255, 255), width=outline_width)
    draw.ellipse(bounds, outline=color, width=line_width)
    draw.line((column - radius, row, column + radius, row), fill=(255, 255, 255), width=outline_width)
    draw.line((column, row - radius, column, row + radius), fill=(255, 255, 255), width=outline_width)
    draw.line((column - radius, row, column + radius, row), fill=color, width=line_width)
    draw.line((column, row - radius, column, row + radius), fill=color, width=line_width)

    font_size = max(18, radius * 2)
    font = _font(font_size)
    offset = radius * 2
    label_x = min(max(radius, column + offset), width - radius)
    label_y = min(max(radius, row - offset), height - radius)
    draw.text(
        (label_x, label_y),
        label,
        anchor="mm",
        font=font,
        fill=color,
        stroke_width=max(2, line_width // 2),
        stroke_fill=(255, 255, 255),
    )


def render_marked_image(example: dict[str, Any], output: Path) -> None:
    """Render non-answer-bearing A/B crosshairs on a temporary PNG."""

    with Image.open(example["image_path"]) as source:
        image = source.convert("RGB")
    width, height = image.size
    radius = max(10, min(32, round(min(width, height) * 0.015)))
    draw = ImageDraw.Draw(image)
    _draw_marker(
        draw,
        point=example["label_points"]["A"],
        label="A",
        color=(230, 32, 32),
        width=width,
        height=height,
        radius=radius,
    )
    _draw_marker(
        draw,
        point=example["label_points"]["B"],
        label="B",
        color=(32, 96, 230),
        width=width,
        height=height,
        radius=radius,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG")


def _prediction_row(example: dict[str, Any], response: Any) -> dict[str, Any]:
    # Deliberately exclude image bytes/path, point coordinates, label mapping,
    # and ground truth.  Scoring reconstructs all truth from annotations.json.
    return {
        "id": example["id"],
        "scene": example["scene"],
        "response": "" if response is None else str(response).strip(),
    }


def _require_canonical_inference(args: argparse.Namespace) -> None:
    actual = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "enable_thinking": args.enable_thinking,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "max_model_len": args.max_model_len,
        "max_images_per_prompt": args.max_images_per_prompt,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
    }
    if not args.disable_thinking or actual != CANONICAL_GENERATION_PROFILE:
        raise ValueError(
            "DA-2K inference requires the canonical non-thinking greedy profile: "
            f"{CANONICAL_GENERATION_PROFILE}"
        )


def _inference_protocol(args: argparse.Namespace, selected_count: int) -> dict[str, Any]:
    return {
        "profile": PROFILE,
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": DATASET_REVISION,
        "release_pair_count": EXPECTED_PAIRS,
        "selected_count": selected_count,
        "start_index": args.start_index,
        "prompt_sha256": PROMPT_SHA256,
        "marker_version": MARKER_VERSION,
        "assignment_version": ASSIGNMENT_VERSION,
        "prediction_fields": ["id", "scene", "response"],
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "custom_data": bool(args.allow_custom_data),
    }


def _build_inference_run_metadata(
    args: argparse.Namespace,
    selected_count: int,
    *,
    created_unix_time: int | float | None = None,
) -> dict[str, Any]:
    metadata = inference_run_metadata(
        args,
        benchmark=DATASET_NAME,
        protocol=_inference_protocol(args, selected_count),
    )
    if created_unix_time is not None:
        metadata["created_unix_time"] = created_unix_time
    return metadata


def _prepare_inference_run_metadata(
    args: argparse.Namespace,
    selected_count: int,
    partial: Path,
) -> dict[str, Any]:
    metadata_path = Path(str(args.output) + ".run.json")
    resume_state_exists = (
        args.output.exists()
        or partial.exists()
        or metadata_path.exists()
        or metadata_path.is_symlink()
    )
    if args.resume and resume_state_exists:
        if not metadata_path.is_file() or metadata_path.is_symlink():
            raise FileNotFoundError(
                "DA-2K resume requires an existing safe inference metadata sidecar: "
                f"{metadata_path}"
            )
        existing = read_json(metadata_path)
        if not isinstance(existing, dict):
            raise ValueError("DA-2K inference metadata sidecar must be a JSON object")
        created_unix_time = existing.get("created_unix_time")
        if isinstance(created_unix_time, bool) or not isinstance(
            created_unix_time, (int, float)
        ):
            raise ValueError("DA-2K inference metadata has an invalid created_unix_time")
        desired = _build_inference_run_metadata(
            args,
            selected_count,
            created_unix_time=created_unix_time,
        )
        if existing != desired:
            raise ValueError(
                "DA-2K resume metadata does not strictly match this inference run"
            )
        return existing

    if not args.resume and partial.exists() and not args.overwrite:
        raise FileExistsError(
            f"Partial output exists; use --resume or --overwrite: {partial}"
        )
    if (
        not args.resume
        and (metadata_path.exists() or metadata_path.is_symlink())
        and not args.overwrite
    ):
        raise FileExistsError(
            f"Inference metadata exists; use --resume or --overwrite: {metadata_path}"
        )
    desired = _build_inference_run_metadata(args, selected_count)
    atomic_write_json(metadata_path, desired)
    return desired


def _index_resume_rows(
    rows: list[Any],
    *,
    source: str,
    selected_ids: set[str],
    conflicting_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    conflicts = conflicting_ids or set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"DA-2K {source} row {index} must be a JSON object")
        identifier = row.get("id")
        if not isinstance(identifier, str) or identifier not in selected_ids:
            raise ValueError(
                f"DA-2K {source} row {index} must have an ID in the selected run"
            )
        if "response" not in row and "prediction" not in row:
            raise ValueError(
                f"DA-2K {source} row {index} must contain response or prediction"
            )
        if identifier in indexed:
            raise ValueError(f"DA-2K {source} contains duplicate ID: {identifier}")
        if identifier in conflicts:
            raise ValueError(
                f"DA-2K final/partial resume files contain conflicting ID: {identifier}"
            )
        indexed[identifier] = row
    return indexed


def run_inference(args: argparse.Namespace) -> None:
    _require_canonical_inference(args)
    all_examples = load_examples(
        args.data_root.resolve(), require_release=not args.allow_custom_data
    )
    examples = select_examples(all_examples, args.start_index, args.max_samples)
    if not examples:
        raise ValueError("DA-2K selection contains no examples")

    partial = validate_output_policy(args.output, args.resume, args.overwrite)
    _prepare_inference_run_metadata(args, len(examples), partial)
    selected_ids = {row["id"] for row in examples}
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("DA-2K prediction JSON must be an array")
        completed = _index_resume_rows(
            final,
            source="final resume file",
            selected_ids=selected_ids,
        )
    if args.resume:
        partial_rows = _index_resume_rows(
            read_jsonl_tolerant(partial),
            source="partial resume file",
            selected_ids=selected_ids,
            conflicting_ids=set(completed),
        )
        completed.update(partial_rows)
    pending = [row for row in examples if row["id"] not in completed]
    print(f"DA-2K: total={len(examples)} completed={len(completed)} pending={len(pending)}")

    if pending:
        generator = VLLMChatGenerator(args)
        for batch_number, batch in enumerate(batched(pending, args.batch_size)):
            with tempfile.TemporaryDirectory(prefix="da2k-marked-") as temporary:
                marked_root = Path(temporary)
                requests: list[dict[str, Any]] = []
                for offset, row in enumerate(batch):
                    marked = marked_root / f"{batch_number:05d}-{offset:04d}.png"
                    render_marked_image(row, marked)
                    requests.append({"prompt": PROMPT, "image_path": marked})
                responses = generator.generate(requests)
            checkpoint = [
                _prediction_row(row, response)
                for row, response in zip(batch, responses, strict=True)
            ]
            completed.update({row["id"]: row for row in checkpoint})
            append_jsonl(partial, checkpoint)

    # Normalize resumed rows too, so stale or user-supplied extra fields can
    # never reintroduce coordinates, images, or answers into predictions.
    ordered = [
        _prediction_row(
            row,
            completed[row["id"]].get(
                "response", completed[row["id"]].get("prediction", "")
            ),
        )
        for row in examples
    ]
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    print(f"Saved {len(ordered)} DA-2K predictions to {args.output}")


def _metric(flags: Iterable[bool]) -> dict[str, Any]:
    values = list(flags)
    correct = sum(values)
    return {
        "accuracy": correct / len(values) if values else 0.0,
        "correct": correct,
        "total": len(values),
    }


def calculate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_scene: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    by_image: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scene[row["scene"]].append(row)
        by_image[row["image_relative"]].append(row)
    return {
        "pair_accuracy": _metric(bool(row["correct"]) for row in rows),
        "extraction_coverage": _metric(row["extraction"] is not None for row in rows),
        "image_all_pairs_accuracy": _metric(
            all(bool(row["correct"]) for row in image_rows)
            for image_rows in by_image.values()
        ),
        "by_scene": {
            scene: _metric(bool(row["correct"]) for row in scene_rows)
            for scene, scene_rows in sorted(by_scene.items())
        },
    }


def _metadata_matches_protocol(metadata: dict[str, Any] | None) -> bool:
    if not isinstance(metadata, dict) or metadata.get("benchmark") != DATASET_NAME:
        return False
    protocol = metadata.get("protocol")
    sampling = metadata.get("sampling")
    engine = metadata.get("engine")
    if not isinstance(protocol, dict) or not isinstance(sampling, dict) or not isinstance(engine, dict):
        return False
    expected_sampling = {
        "temperature": 0.0,
        "top_p": None,
        "top_k": None,
        "min_p": None,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "enable_thinking": False,
        "max_tokens": 16,
        "seed": 0,
    }
    return (
        sampling == expected_sampling
        and engine.get("max_model_len") == 32_768
        and engine.get("max_images_per_prompt") == 1
        and engine.get("min_pixels") == 50_176
        and engine.get("max_pixels") == 1_003_520
        and protocol.get("profile") == PROFILE
        and protocol.get("dataset_revision") == DATASET_REVISION
        and protocol.get("selected_count") == EXPECTED_PAIRS
        and protocol.get("start_index") == 0
        and protocol.get("prompt_sha256") == PROMPT_SHA256
        and protocol.get("marker_version") == MARKER_VERSION
        and protocol.get("assignment_version") == ASSIGNMENT_VERSION
        and protocol.get("min_pixels") == 50_176
        and protocol.get("max_pixels") == 1_003_520
        and protocol.get("custom_data") is False
    )


def run_scoring(args: argparse.Namespace) -> None:
    resolved_paths = {
        "predictions": args.predictions.resolve(),
        "output": args.output.resolve(),
        "metrics": args.metrics.resolve(),
    }
    if len(set(resolved_paths.values())) != len(resolved_paths):
        raise ValueError("DA-2K predictions, scored output, and metrics paths must be distinct")
    if not args.overwrite:
        for name, path in (("Score output", args.output), ("Metrics output", args.metrics)):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"{name} exists; use --overwrite: {path}")

    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("DA-2K predictions must be a non-empty JSON array")
    metadata = prediction_run_metadata(args.predictions)
    if metadata is not None and metadata.get("benchmark") != DATASET_NAME:
        raise ValueError("Prediction metadata is not for DA-2K")

    examples = load_examples(
        args.data_root.resolve(), require_release=not args.allow_custom_data
    )
    truth = {row["id"]: row for row in examples}
    identifiers = [str(row.get("id")) for row in predictions]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("DA-2K predictions contain duplicate IDs")
    unknown = set(identifiers) - set(truth)
    if unknown:
        raise ValueError(f"DA-2K predictions contain unknown IDs: {sorted(unknown)[:5]}")
    missing = set(truth) - set(identifiers)
    if missing and not args.allow_partial:
        raise ValueError(
            f"DA-2K predictions are incomplete ({len(missing)} missing); use --allow-partial for diagnostics"
        )

    scored: list[dict[str, Any]] = []
    for prediction in predictions:
        example = truth[str(prediction["id"])]
        response_value = prediction.get("response", prediction.get("prediction", ""))
        response = "" if response_value is None else str(response_value).strip()
        extraction = extract_choice(response, "AB")
        scored.append(
            {
                "id": example["id"],
                "scene": example["scene"],
                "image_relative": example["image_relative"],
                "pair_index": example["pair_index"],
                "response": response,
                "answer": example["answer"],
                "extraction": extraction,
                "correct": extraction == example["answer"],
            }
        )

    metrics = calculate_metrics(scored)
    release_complete = (
        not args.allow_custom_data
        and len(scored) == EXPECTED_PAIRS
        and set(identifiers) == set(truth)
    )
    metrics["evaluation_protocol"] = {
        "benchmark": DATASET_NAME,
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": DATASET_REVISION,
        "primary_metric": "pair accuracy",
        "requires_llm_judge": False,
        "deterministic_ab_assignment": ASSIGNMENT_VERSION,
        "release_complete": release_complete,
        "canonical_inference_profile": release_complete and _metadata_matches_protocol(metadata),
        "official_depth_model_protocol": False,
        "official_comparable": False,
        "official_comparable_reason": OFFICIAL_COMPARABLE_REASON,
        "protocol_note": (
            "This is an ARC-Zero marked-point MLLM adaptation; the original DA-2K "
            "protocol compares predicted depth values at unmodified-image coordinates."
        ),
        "advertised_counts": {"images": ADVERTISED_IMAGES, "point_pairs": ADVERTISED_PAIRS},
        "pinned_release_counts": {"images": EXPECTED_IMAGES, "point_pairs": EXPECTED_PAIRS},
    }
    metrics["inference_run"] = metadata
    atomic_write_json(args.output, scored)
    atomic_write_json(args.metrics, metrics)
    accuracy = metrics["pair_accuracy"]
    print(
        f"DA-2K pair accuracy: {accuracy['accuracy'] * 100:.2f}% "
        f"({accuracy['correct']}/{accuracy['total']})"
    )


def _collection_digest(data_root: Path, paths: Iterable[str]) -> tuple[str, int, int]:
    digest = hashlib.sha256()
    total_bytes = 0
    content_hashes: set[str] = set()
    for relative in sorted(paths):
        path = data_root.joinpath(*PurePosixPath(relative).parts)
        size = path.stat().st_size
        file_hash = sha256_file(path)
        digest.update(f"{relative}\t{size}\t{file_hash}\n".encode("utf-8"))
        total_bytes += size
        content_hashes.add(file_hash)
    return digest.hexdigest(), total_bytes, len(content_hashes)


def run_validation(args: argparse.Namespace) -> None:
    root = args.data_root.resolve()
    examples = load_examples(root, require_release=not args.allow_custom_data)
    image_paths = sorted({row["image_relative"] for row in examples})
    image_digest, image_bytes, unique_contents = _collection_digest(root, image_paths)
    formats: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []
    for relative in image_paths:
        with Image.open(root.joinpath(*PurePosixPath(relative).parts)) as image:
            formats[str(image.format or "unknown").lower()] += 1
            widths.append(image.width)
            heights.append(image.height)

    output_resolved = args.output.resolve()
    all_files = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.resolve() != output_resolved
    )
    release_digest, release_bytes, _ = _collection_digest(root, all_files)
    official_complete = not args.allow_custom_data
    if official_complete:
        checks = {
            "image collection SHA-256": (image_digest, IMAGE_COLLECTION_SHA256),
            "image bytes": (image_bytes, EXPECTED_IMAGE_BYTES),
            "unique image contents": (unique_contents, EXPECTED_UNIQUE_IMAGE_CONTENTS),
            "image formats": (dict(sorted(formats.items())), EXPECTED_IMAGE_FORMATS),
            "release files": (len(all_files), EXPECTED_RELEASE_FILES),
            "release bytes": (release_bytes, EXPECTED_RELEASE_BYTES),
            "release collection SHA-256": (release_digest, RELEASE_COLLECTION_SHA256),
        }
        failures = [
            f"{name}: got {actual!r}, expected {expected!r}"
            for name, (actual, expected) in checks.items()
            if actual != expected
        ]
        if failures:
            raise ValueError("Pinned DA-2K content mismatch: " + "; ".join(failures))

    scene_images = Counter(row["image_relative"] for row in examples)
    manifest = {
        "benchmark": DATASET_NAME,
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": DATASET_REVISION,
        "dataset_license": DATASET_LICENSE,
        "source_archive": {
            "path": ARCHIVE_FILENAME,
            "size": ARCHIVE_SIZE,
            "sha256": ARCHIVE_SHA256,
        },
        "advertised_counts": {"images": ADVERTISED_IMAGES, "point_pairs": ADVERTISED_PAIRS},
        "pinned_release_counts": {
            "annotated_images": len(image_paths),
            "point_pairs": len(examples),
            "unique_image_contents": unique_contents,
        },
        "release_count_note": (
            "The immutable archive contains 1,033 annotated image paths and 2,068 pairs; "
            "the dataset card's 1K/2K figures are rounded and no 1,000/2,000 subset is defined."
        ),
        "annotations": {
            "path": "annotations.json",
            "size": (root / "annotations.json").stat().st_size,
            "sha256": sha256_file(root / "annotations.json"),
            "coordinate_order": "[height, width]",
            "closer_point_value": "point1",
        },
        "scene_image_counts": dict(
            sorted(Counter(path.split("/")[1] for path in image_paths).items())
        ),
        "scene_pair_counts": dict(sorted(Counter(row["scene"] for row in examples).items())),
        "annotations_per_image": dict(
            sorted(Counter(scene_images.values()).items())
        ),
        "answer_counts_after_deterministic_assignment": dict(
            sorted(Counter(row["answer"] for row in examples).items())
        ),
        "assignment_version": ASSIGNMENT_VERSION,
        "marker_version": MARKER_VERSION,
        "prompt_sha256": PROMPT_SHA256,
        "image_files": len(image_paths),
        "image_bytes": image_bytes,
        "image_collection_sha256": image_digest,
        "image_formats": dict(sorted(formats.items())),
        "image_width_range": [min(widths), max(widths)],
        "image_height_range": [min(heights), max(heights)],
        "release_file_count": len(all_files),
        "release_bytes": release_bytes,
        "release_collection_sha256": release_digest,
        "official_data_complete": official_complete,
        "primary_metric": "pair accuracy",
        "official_depth_model_protocol": False,
        "official_comparable": False,
        "official_comparable_reason": OFFICIAL_COMPARABLE_REASON,
    }
    atomic_write_json(args.output, manifest)
    print(f"Validated {len(image_paths)} DA-2K images and {len(examples)} point pairs")


def _add_data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--allow-custom-data",
        action="store_true",
        help="Permit fixture/custom data instead of enforcing the pinned release",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Run marked-point vLLM inference")
    add_vllm_arguments(infer)
    _add_data_arguments(infer)
    infer.set_defaults(
        func=run_inference,
        enable_thinking=False,
        disable_thinking=True,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        max_tokens=16,
        max_model_len=32_768,
        batch_size=16,
        max_images_per_prompt=1,
        seed=0,
    )

    score = subparsers.add_parser("score", help="Score deterministic A/B predictions")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--overwrite", action="store_true")
    score.add_argument("--allow-partial", action="store_true")
    _add_data_arguments(score)
    score.set_defaults(func=run_scoring)

    validate = subparsers.add_parser("validate", help="Validate the pinned DA-2K release")
    _add_data_arguments(validate)
    validate.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    validate.add_argument("--overwrite", action="store_true")
    validate.set_defaults(func=run_validation)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
