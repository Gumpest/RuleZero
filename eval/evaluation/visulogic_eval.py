#!/usr/bin/env python3
"""Pinned VisuLogic validation, local vLLM inference, and exact scoring."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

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
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "VisuLogic"

DATASET_REPOSITORY = "VisuLogic/VisuLogic"
DATASET_REVISION = "3e483f8cca0bc766ecc5f70299f2b8a34b5035ca"
EVALUATOR_REPOSITORY = "VisuLogic-Benchmark/VisuLogic-Eval"
EVALUATOR_REVISION = "00fba6ddafdc0d6805a4b9455c8df36502aeda2a"
VLMEVALKIT_REPOSITORY = "open-compass/VLMEvalKit"
VLMEVALKIT_REVISION = "1a0194d0598c91bd45ec8a15e06095c61ebd3284"
VLMEVALKIT_PR = 944

DATA_FILENAME = "data.jsonl"
DATA_SIZE = 294_456
DATA_SHA256 = "969ff4407a433f7282d52635dc4f30bdeacd6ac0e4ea31cf604b85313c8562c0"
IMAGES_FILENAME = "images.zip"
IMAGES_SIZE = 35_713_870
IMAGES_SHA256 = "86157164e4ee61296ed923dca61c115f08ba0633ca7c973029dbec3e0edf555b"

EXPECTED_ROWS = 1_000
EXPECTED_IDS = tuple(f"{index:05d}" for index in range(EXPECTED_ROWS))
EXPECTED_FIELDS = frozenset(("id", "image_path", "question", "label", "tag"))
EXPECTED_CATEGORY_COUNTS = {
    "Quantitative Reasoning": 353,
    "Spatial Reasoning": 231,
    "Positional Reasoning": 136,
    "Attribute Reasoning": 82,
    "Stylistic Reasoning": 90,
    "Other": 108,
}
EXPECTED_LABEL_COUNTS = {"A": 231, "B": 267, "C": 252, "D": 250}
EXPECTED_IMAGE_FORMATS = {"jpeg": 67, "png": 933}
EXPECTED_DECODED_IMAGE_BYTES = 43_313_453

# models/prompts.py:COT_PROMPT at EVALUATOR_REVISION. Keep this byte-for-byte
# stable: score comparability uses it as part of the recorded run protocol.
COT_PROMPT = (
    "Solve the complex visual logical reasoning problem through step-by-step reasoning. "
    "Think about the reasoning process first and answer the question following this "
    "format: Answer: \\boxed{$LETTER}."
)
PROMPT_ASSEMBLY_VERSION = "pinned-qwen-question-plus-cot-v1"
PROMPT_ASSEMBLY = {
    "version": PROMPT_ASSEMBLY_VERSION,
    "source": f"{EVALUATOR_REPOSITORY}@{EVALUATOR_REVISION}:models/qwenvl_model.py",
    "template": "{question}{COT_PROMPT}",
    "question_transform": "verbatim",
    "separator": "",
    "cot_prompt": COT_PROMPT,
}
PARSER_NAME = "benchmark-author-vlmevalkit-deterministic-hardened-v1"
PARSER_SOURCE = {
    "repository": VLMEVALKIT_REPOSITORY,
    "revision": VLMEVALKIT_REVISION,
    "pull_request": VLMEVALKIT_PR,
    "path": "vlmeval/dataset/utils/visulogic.py",
    "mode": "exact_matching",
    "local_hardening": "last valid boxed answer and standalone A-D explicit phrases",
}
CANONICAL_GENERATION_PROFILE = {
    # The paper's CoT is an explicit visible prompt. Qwen3.5 native thinking is
    # disabled so it does not add a second hidden reasoning loop.
    "enable_thinking": False,
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "max_tokens": 8192,
    "seed": 0,
    "max_model_len": 32768,
    "min_pixels": 64 * 28 * 28,
    "max_pixels": 1280 * 28 * 28,
    "max_images_per_prompt": 1,
}
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 512 * 1024 * 1024


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reject_path_aliases(**paths: Path | str | None) -> None:
    """Reject resolved-path and existing hard-link aliases before any write."""

    resolved: list[tuple[str, Path, Path]] = []
    for name, value in paths.items():
        if value is None:
            continue
        original = Path(value)
        try:
            canonical = original.resolve(strict=False)
        except RuntimeError as error:
            raise ValueError(f"Cannot resolve {name} path: {original}") from error
        for other_name, other_original, other_canonical in resolved:
            same = canonical == other_canonical
            if not same and original.exists() and other_original.exists():
                try:
                    same = os.path.samefile(original, other_original)
                except OSError:
                    same = False
            if same:
                raise ValueError(
                    f"Path alias is not allowed: {name} and {other_name} both resolve to "
                    f"{canonical}"
                )
        resolved.append((name, original, canonical))


_RUN_CONTRACT_KEYS = ("benchmark", "model_path", "sampling", "engine", "protocol")


def _run_contract(metadata: dict[str, Any]) -> dict[str, Any]:
    return {key: metadata.get(key) for key in _RUN_CONTRACT_KEYS}


def run_metadata_signature(metadata: dict[str, Any]) -> str:
    payload = json.dumps(
        _run_contract(metadata), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _run_state(
    metadata: dict[str, Any], *, completed: bool, prediction_count: int
) -> dict[str, Any]:
    state = dict(metadata)
    state["run_signature_sha256"] = run_metadata_signature(state)
    state["status"] = "completed" if completed else "in_progress"
    state["completed"] = completed
    state["prediction_count"] = prediction_count
    return state


def _validate_resume_metadata(
    metadata_path: Path, desired: dict[str, Any]
) -> dict[str, Any]:
    existing = read_json(metadata_path)
    if not isinstance(existing, dict):
        raise ValueError(f"VisuLogic run metadata must be a JSON object: {metadata_path}")
    stored_signature = existing.get("run_signature_sha256")
    if not isinstance(stored_signature, str) or stored_signature != run_metadata_signature(existing):
        raise ValueError("Refusing to resume VisuLogic with invalid run metadata signature")
    if _run_contract(existing) != _run_contract(desired):
        raise ValueError("Refusing to resume VisuLogic with changed full run metadata")
    if stored_signature != desired["run_signature_sha256"]:
        raise ValueError("Refusing to resume VisuLogic with a different run signature")
    status = existing.get("status")
    if status not in ("in_progress", "completed"):
        raise ValueError("Refusing to resume VisuLogic with invalid run status")
    completed = existing.get("completed")
    if not isinstance(completed, bool) or completed != (status == "completed"):
        raise ValueError("Refusing to resume VisuLogic with inconsistent run completion metadata")
    prediction_count = existing.get("prediction_count")
    if not isinstance(prediction_count, int) or isinstance(prediction_count, bool) or prediction_count < 0:
        raise ValueError("Refusing to resume VisuLogic with invalid prediction_count")
    return existing


def _data_path(data_root: Path, data_file: Path | None) -> Path:
    path = Path(data_file) if data_file is not None else data_root / DATA_FILENAME
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"VisuLogic data file does not exist: {path}")
    return path


def _archive_path(data_root: Path, images_archive: Path | None) -> Path:
    path = Path(images_archive) if images_archive is not None else data_root / IMAGES_FILENAME
    return path.resolve()


def _safe_image_path(value: Any, *, identifier: str | None = None) -> PurePosixPath:
    if not isinstance(value, str) or not value:
        raise ValueError(f"VisuLogic image_path must be a non-empty string: {value!r}")
    if "\\" in value:
        raise ValueError(f"VisuLogic image_path may not contain backslashes: {value!r}")
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"Unsafe VisuLogic image_path: {value!r}")
    if relative.as_posix() != value:
        raise ValueError(f"Non-canonical VisuLogic image_path: {value!r}")
    if identifier is not None and relative != PurePosixPath("images", f"{identifier}.png"):
        raise ValueError(
            f"VisuLogic image_path does not match ID {identifier!r}: {value!r}"
        )
    return relative


def resolve_image(data_root: Path, example_or_path: dict[str, Any] | str) -> Path:
    if isinstance(example_or_path, dict):
        value = example_or_path.get("image_path")
        identifier = str(example_or_path.get("id", "")) or None
    else:
        value = example_or_path
        identifier = None
    relative = _safe_image_path(value, identifier=identifier)
    root = Path(data_root).resolve()
    unresolved = root.joinpath(*relative.parts)
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"VisuLogic image path may not traverse a symlink: {unresolved}")
    resolved = unresolved.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"VisuLogic image escapes the data root: {value!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"VisuLogic image does not exist: {resolved}")
    return resolved


def _parse_example(raw: Any, *, line_number: int, include_label: bool) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"VisuLogic line {line_number} must be a JSON object")
    fields = frozenset(raw)
    if fields != EXPECTED_FIELDS:
        missing = sorted(EXPECTED_FIELDS - fields)
        extra = sorted(fields - EXPECTED_FIELDS)
        raise ValueError(
            f"VisuLogic line {line_number} has invalid fields; missing={missing}, extra={extra}"
        )
    identifier = raw["id"]
    if not isinstance(identifier, str) or re.fullmatch(r"\d{5}", identifier) is None:
        raise ValueError(f"VisuLogic line {line_number} has invalid ID: {identifier!r}")
    image_path = str(_safe_image_path(raw["image_path"], identifier=identifier))
    question = raw["question"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"VisuLogic line {line_number} has an empty question")
    tag = raw["tag"]
    if not isinstance(tag, str) or tag not in EXPECTED_CATEGORY_COUNTS:
        raise ValueError(f"VisuLogic line {line_number} has invalid tag: {tag!r}")
    example = {
        "id": identifier,
        "image_path": image_path,
        "question": question,
        "tag": tag,
    }
    if include_label:
        label = raw["label"]
        if not isinstance(label, str) or label.upper() not in EXPECTED_LABEL_COUNTS:
            raise ValueError(f"VisuLogic line {line_number} has invalid label: {label!r}")
        if label != label.upper():
            raise ValueError(f"VisuLogic line {line_number} label must be uppercase: {label!r}")
        example["label"] = label
    return example


def load_examples(
    data_root: Path,
    data_file: Path | None = None,
    *,
    include_labels: bool = False,
) -> list[dict[str, Any]]:
    """Load strict VisuLogic rows, omitting ground truth unless requested."""

    path = _data_path(Path(data_root).resolve(), data_file)
    examples: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"VisuLogic line {line_number} is blank")
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on VisuLogic line {line_number}") from error
            examples.append(
                _parse_example(raw, line_number=line_number, include_label=include_labels)
            )
    ids = [row["id"] for row in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("VisuLogic IDs are not unique")
    return examples


def validate_official_statistics(
    examples: list[dict[str, Any]], *, require_labels: bool
) -> None:
    ids = [row["id"] for row in examples]
    if ids != list(EXPECTED_IDS):
        raise ValueError(
            "VisuLogic IDs/order do not match the complete release 00000..00999"
        )
    category_counts = Counter(row["tag"] for row in examples)
    if dict(category_counts) != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(
            f"VisuLogic category counts differ from the pinned release: {dict(category_counts)}"
        )
    if require_labels:
        label_counts = Counter(row["label"] for row in examples)
        if dict(label_counts) != EXPECTED_LABEL_COUNTS:
            raise ValueError(
                f"VisuLogic label counts differ from the pinned release: {dict(label_counts)}"
            )


def _validate_pinned_transport(data_root: Path, data_path: Path) -> Path:
    expected_data = (data_root / DATA_FILENAME).resolve()
    if data_path != expected_data:
        raise ValueError(f"Pinned VisuLogic data must be loaded from {expected_data}")
    archive = (data_root / IMAGES_FILENAME).resolve()
    checks = (
        (data_path, DATA_SIZE, DATA_SHA256),
        (archive, IMAGES_SIZE, IMAGES_SHA256),
    )
    for path, expected_size, expected_sha256 in checks:
        if not path.is_file():
            raise FileNotFoundError(f"Pinned VisuLogic file does not exist: {path}")
        size = path.stat().st_size
        if size != expected_size:
            raise ValueError(
                f"VisuLogic size mismatch for {path.name}: expected {expected_size}, got {size}"
            )
        digest = sha256_file(path)
        if digest != expected_sha256:
            raise ValueError(
                f"VisuLogic SHA-256 mismatch for {path.name}: "
                f"expected {expected_sha256}, got {digest}"
            )
    return archive


def _image_format(raw: bytes, *, image_name: str) -> str:
    if raw.startswith(b"\xff\xd8\xff"):
        signature_format = "jpeg"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        signature_format = "png"
    else:
        raise ValueError(f"Unsupported image encoding for {image_name}")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            pillow_format = str(image.format or "").lower()
            image.verify()
    except Exception as error:
        raise ValueError(f"Unreadable VisuLogic image: {image_name}") from error
    if pillow_format == "jpg":
        pillow_format = "jpeg"
    if pillow_format != signature_format:
        raise ValueError(
            f"Image signature/decoder disagreement for {image_name}: "
            f"{signature_format} vs {pillow_format}"
        )
    return signature_format


def _validate_archive_member_name(name: str) -> PurePosixPath:
    if not name or "\\" in name:
        raise ValueError(f"Unsafe VisuLogic ZIP member: {name!r}")
    normalized = name[:-1] if name.endswith("/") else name
    relative = PurePosixPath(normalized)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"Unsafe VisuLogic ZIP member: {name!r}")
    return relative


def inspect_images_archive(
    archive_path: Path | str, expected_paths: Iterable[str]
) -> dict[str, Any]:
    """Validate ZIP structure and image payloads without trusting suffixes."""

    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"VisuLogic image archive does not exist: {archive_path}")
    expected = {str(_safe_image_path(path)) for path in expected_paths}
    expected_directories = {
        f"{PurePosixPath(path).parts[0]}/" for path in expected if PurePosixPath(path).parts
    }
    formats: Counter[str] = Counter()
    decoded_bytes = 0
    try:
        with zipfile.ZipFile(archive_path) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise ValueError("VisuLogic image archive contains duplicate members")
            files: dict[str, zipfile.ZipInfo] = {}
            directories: set[str] = set()
            for info in infos:
                _validate_archive_member_name(info.filename)
                mode = info.external_attr >> 16
                if mode and stat.S_ISLNK(mode):
                    raise ValueError(
                        f"VisuLogic image archive contains a symlink: {info.filename}"
                    )
                if info.flag_bits & 0x1:
                    raise ValueError(
                        f"VisuLogic image archive contains an encrypted member: {info.filename}"
                    )
                if info.is_dir():
                    directories.add(info.filename)
                else:
                    files[info.filename] = info
            if set(files) != expected:
                missing = sorted(expected - set(files))
                extra = sorted(set(files) - expected)
                raise ValueError(
                    "VisuLogic image archive members differ from data.jsonl; "
                    f"missing={missing[:5]}, extra={extra[:5]}"
                )
            if not directories.issubset(expected_directories):
                raise ValueError(
                    f"VisuLogic image archive contains unexpected directories: "
                    f"{sorted(directories - expected_directories)[:5]}"
                )
            total_declared = sum(info.file_size for info in files.values())
            if total_declared > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise ValueError("VisuLogic image archive exceeds the safe extraction limit")
            for name in sorted(files):
                raw = archive.read(files[name])
                if len(raw) != files[name].file_size:
                    raise ValueError(f"Truncated VisuLogic ZIP member: {name}")
                decoded_bytes += len(raw)
                formats[_image_format(raw, image_name=name)] += 1
    except zipfile.BadZipFile as error:
        raise ValueError(f"Invalid VisuLogic image archive: {archive_path}") from error
    return {
        "count": len(expected),
        "formats": dict(sorted(formats.items())),
        "decoded_bytes": decoded_bytes,
    }


def _validate_local_images(
    data_root: Path,
    expected_paths: Iterable[str],
    *,
    archive_path: Path | None = None,
) -> dict[str, Any]:
    expected = {str(_safe_image_path(path)) for path in expected_paths}
    image_root = data_root / "images"
    if image_root.is_symlink():
        raise ValueError(f"VisuLogic images directory may not be a symlink: {image_root}")
    if not image_root.is_dir():
        raise FileNotFoundError(
            f"VisuLogic images are missing: {image_root}. Run VisuLogic/download_data.sh"
        )
    for path in image_root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"VisuLogic images may not contain symlinks: {path}")
    actual = {
        path.relative_to(data_root).as_posix()
        for path in image_root.rglob("*")
        if path.is_file()
    }
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"Extracted VisuLogic images differ from data.jsonl; "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    formats: Counter[str] = Counter()
    decoded_bytes = 0
    archive = zipfile.ZipFile(archive_path) if archive_path is not None else None
    try:
        for name in sorted(expected):
            image_path = resolve_image(data_root, name)
            raw = image_path.read_bytes()
            if archive is not None and raw != archive.read(name):
                raise ValueError(f"Extracted VisuLogic image differs from pinned ZIP: {name}")
            decoded_bytes += len(raw)
            formats[_image_format(raw, image_name=name)] += 1
    finally:
        if archive is not None:
            archive.close()
    return {
        "count": len(expected),
        "formats": dict(sorted(formats.items())),
        "decoded_bytes": decoded_bytes,
    }


def extract_images_archive(
    archive_path: Path | str, data_root: Path, expected_paths: Iterable[str]
) -> bool:
    """Safely and atomically extract the image directory; return whether it changed."""

    archive_path = Path(archive_path)
    data_root = Path(data_root).resolve()
    expected = sorted({str(_safe_image_path(path)) for path in expected_paths})
    inspect_images_archive(archive_path, expected)
    target = data_root / "images"
    if target.exists() or target.is_symlink():
        _validate_local_images(data_root, expected, archive_path=archive_path)
        return False
    data_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=".visulogic-images.", dir=data_root))
    try:
        with zipfile.ZipFile(archive_path) as archive:
            info_by_name = {
                info.filename: info for info in archive.infolist() if not info.is_dir()
            }
            for name in expected:
                destination = staging_root.joinpath(*PurePosixPath(name).parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info_by_name[name]) as source, destination.open("xb") as sink:
                    shutil.copyfileobj(source, sink)
                    sink.flush()
                    os.fsync(sink.fileno())
        staged_images = staging_root / "images"
        _validate_local_images(staging_root, expected, archive_path=archive_path)
        os.replace(staged_images, target)
        staging_root.rmdir()
        return True
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise


def build_prompt(example: dict[str, Any]) -> str:
    return f"{example['question']}{COT_PROMPT}"


def _boxed_contents(text: str) -> list[str]:
    contents: list[str] = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth = 1
        cursor = start
        while cursor < len(text) and depth:
            if text[cursor] == "{" and (cursor == 0 or text[cursor - 1] != "\\"):
                depth += 1
            elif text[cursor] == "}" and (cursor == 0 or text[cursor - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    contents.append(text[start:cursor])
                    break
            cursor += 1
    return contents


def _normalize_choice(value: str) -> str | None:
    candidate = value.strip().replace("$", "")
    wrappers = ("text", "mathrm", "mathbf", "textbf", "rm")
    changed = True
    while changed:
        changed = False
        for wrapper in wrappers:
            match = re.fullmatch(rf"\\{wrapper}\s*\{{(.*)\}}", candidate, re.DOTALL)
            if match:
                candidate = match.group(1).strip()
                changed = True
                break
    match = re.fullmatch(r"[\s\(\[]*([A-Da-d])[\s\)\]\.!]*", candidate)
    return match.group(1).upper() if match else None


_EXPLICIT_ANSWER = re.compile(
    r"(?ix)\b(?:"
    r"(?:the\s+)?(?:(?:final|correct)\s+)?answer(?:\s+is|\s+should\s+be|\s*:)"
    r"|(?:my\s+)?(?:final\s+)?(?:choice|option)(?:\s+is|\s*:|\s*\#)?"
    r"|(?:i\s+)?(?:choose|select)\s+(?:the\s+)?(?:option|choice)?"
    r")\s*(?:(?:option|choice)\s*)?(?:is\s*)?(?:[:=\#-]\s*)?"
    r"(?:\*{1,2}|_{1,2})?(?:\\boxed\s*\{\s*)?"
    r"(?:\\(?:text|mathrm|mathbf|textbf)\s*\{\s*)?"
    r"[\(\[]?\s*(?<![A-Za-z0-9_])([A-D])(?![A-Za-z0-9_])"
    r"\s*[\)\]]?(?:\*{1,2}|_{1,2})?"
)
_AMBIGUOUS_FOLLOWUP = re.compile(
    r"(?ix)^\s*(?:[\}\$*.]\s*)*(?:,|/|\bor\b|\band\b)\s*"
    r"(?:(?:option|choice)\s*)?[A-D]\b"
)


def extract_answer_with_method(response: Any) -> tuple[str | None, str | None]:
    text = str(response or "").strip()
    last_boxed: str | None = None
    for content in _boxed_contents(text):
        choice = _normalize_choice(content)
        if choice is not None:
            last_boxed = choice
    if last_boxed is not None:
        return last_boxed, "boxed"
    explicit: str | None = None
    for match in _EXPLICIT_ANSWER.finditer(text):
        if _AMBIGUOUS_FOLLOWUP.match(text[match.end() :]):
            continue
        explicit = match.group(1).upper()
    if explicit is not None:
        return explicit, "explicit"
    return None, None


def extract_answer(response: Any) -> str | None:
    return extract_answer_with_method(response)[0]


def _select_rows(
    examples: list[dict[str, Any]], start_index: int, max_samples: int
) -> list[dict[str, Any]]:
    if start_index < 0:
        raise ValueError("--start-index must be non-negative")
    selected = examples[start_index:]
    return selected[:max_samples] if max_samples > 0 else selected


def _prediction_row(
    example: dict[str, Any], response: Any, generation: dict[str, Any] | None = None
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": example["id"],
        "image_path": example["image_path"],
        "question": example["question"],
        "tag": example["tag"],
        "response": str(response or "").strip(),
    }
    if generation is not None:
        row["generation"] = generation
    return row


def _validate_inference_protocol(args: argparse.Namespace) -> None:
    if args.enable_thinking or not args.disable_thinking:
        raise ValueError("The VisuLogic paper-CoT profile requires --disable-thinking")
    actual = {
        "enable_thinking": args.enable_thinking,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "max_model_len": args.max_model_len,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "max_images_per_prompt": args.max_images_per_prompt,
    }
    mismatches = {
        name: {"expected": expected, "actual": actual[name]}
        for name, expected in CANONICAL_GENERATION_PROFILE.items()
        if actual[name] != expected
    }
    if mismatches:
        raise ValueError(
            f"VisuLogic requires the canonical greedy/image profile: {mismatches}"
        )


def _inference_protocol(
    args: argparse.Namespace,
    *,
    data_path: Path,
    selected_count: int,
    pinned_release: bool,
) -> dict[str, Any]:
    return {
        "split": "full",
        "selected_count": selected_count,
        "start_index": args.start_index,
        "max_samples": args.max_samples,
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": DATASET_REVISION,
        "data_sha256": sha256_file(data_path),
        "evaluator_repository": EVALUATOR_REPOSITORY,
        "evaluator_revision": EVALUATOR_REVISION,
        "prompt_mode": "official-paper-cot",
        "prompt_assembly": PROMPT_ASSEMBLY,
        "generation_profile": CANONICAL_GENERATION_PROFILE,
        "parser": PARSER_NAME,
        "parser_source": PARSER_SOURCE,
        "llm_extraction_fallback": False,
        "metric": "exact multiple-choice accuracy",
        "pinned_release": pinned_release,
    }


def run_inference(args: argparse.Namespace) -> None:
    _validate_inference_protocol(args)
    root = args.data_root.resolve()
    data_path = _data_path(root, args.data_file)
    pinned_release = args.data_file is None
    archive_path = None
    if pinned_release:
        archive_path = _validate_pinned_transport(root, data_path)
    # Ground-truth labels are deliberately omitted from inference-time rows.
    examples = load_examples(root, args.data_file, include_labels=False)
    if pinned_release:
        validate_official_statistics(examples, require_labels=False)
        image_stats = _validate_local_images(
            root,
            [row["image_path"] for row in examples],
            archive_path=archive_path,
        )
        if (
            image_stats["formats"] != EXPECTED_IMAGE_FORMATS
            or image_stats["decoded_bytes"] != EXPECTED_DECODED_IMAGE_BYTES
        ):
            raise ValueError("Extracted VisuLogic images differ from the pinned release")
    examples = _select_rows(examples, args.start_index, args.max_samples)

    partial = Path(str(args.output) + ".partial.jsonl")
    metadata_path = Path(str(args.output) + ".run.json")
    reject_path_aliases(
        data=data_path,
        archive=archive_path,
        output=args.output,
        partial=partial,
        run_metadata=metadata_path,
    )
    protocol = _inference_protocol(
        args,
        data_path=data_path,
        selected_count=len(examples),
        pinned_release=pinned_release,
    )
    inference_metadata = inference_run_metadata(
        args, benchmark="VisuLogic", protocol=protocol
    )
    # EvalCommon omits top-p/top-k/min-p when temperature is zero. Preserve the
    # complete guarded VisuLogic profile in the signed provenance contract.
    inference_metadata["sampling"].update(
        {
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
        }
    )
    desired_metadata = _run_state(
        inference_metadata,
        completed=False,
        prediction_count=0,
    )
    artifacts_exist = args.output.exists() or partial.exists()
    existing_metadata = None
    if args.resume:
        if artifacts_exist and not metadata_path.is_file():
            raise ValueError(
                "Refusing to resume VisuLogic output/checkpoint without matching .run.json metadata"
            )
        if metadata_path.exists():
            existing_metadata = _validate_resume_metadata(metadata_path, desired_metadata)
            desired_metadata["created_unix_time"] = existing_metadata.get(
                "created_unix_time", desired_metadata["created_unix_time"]
            )
    elif not args.overwrite and (partial.exists() or metadata_path.exists()):
        raise FileExistsError(
            f"VisuLogic checkpoint metadata exists; use --resume or --overwrite: {metadata_path}"
        )
    partial = validate_output_policy(args.output, args.resume, args.overwrite)
    by_id = {row["id"]: row for row in examples}
    completed: dict[str, dict[str, Any]] = {}

    def add_completed(
        rows: Any, *, source: str, allow_identical_duplicates: bool
    ) -> None:
        if not isinstance(rows, list):
            raise ValueError("VisuLogic prediction/checkpoint data must be a JSON array")
        seen: dict[str, dict[str, Any]] = {}
        for raw in rows:
            if not isinstance(raw, dict) or "id" not in raw:
                raise ValueError("VisuLogic prediction/checkpoint row is missing an ID")
            identifier = str(raw["id"])
            if identifier not in by_id:
                raise ValueError(
                    f"Resume file contains VisuLogic ID outside this run: {identifier}"
                )
            normalized = _prediction_row(
                by_id[identifier],
                raw.get("response", raw.get("prediction", "")),
                raw.get("generation") if isinstance(raw.get("generation"), dict) else None,
            )
            if identifier in seen:
                if not allow_identical_duplicates or seen[identifier] != normalized:
                    raise ValueError(f"Conflicting duplicate VisuLogic ID in {source}: {identifier}")
                continue
            seen[identifier] = normalized
            if identifier in completed:
                if completed[identifier] != normalized:
                    raise ValueError(
                        f"Conflicting VisuLogic final/checkpoint overlap for ID {identifier}"
                    )
                continue
            completed[identifier] = normalized

    if args.resume and args.output.exists():
        add_completed(
            read_json(args.output), source="final output", allow_identical_duplicates=False
        )
    if args.resume and partial.exists():
        add_completed(
            read_jsonl_tolerant(partial),
            source="partial checkpoint",
            allow_identical_duplicates=True,
        )
    if existing_metadata is not None and existing_metadata["completed"]:
        if not args.output.is_file() or existing_metadata["prediction_count"] != len(completed):
            raise ValueError(
                "Refusing to resume VisuLogic from inconsistent completed-run metadata"
            )

    atomic_write_json(
        metadata_path,
        _run_state(
            desired_metadata, completed=False, prediction_count=len(completed)
        ),
    )

    pending = [row for row in examples if row["id"] not in completed]
    print(
        f"VisuLogic full: total={len(examples)} completed={len(completed)} "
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
            generation_metadata = getattr(generator, "last_generation_metadata", None)
            checkpoint: list[dict[str, Any]] = []
            for index, (row, response) in enumerate(zip(batch, responses, strict=True)):
                generation = None
                if (
                    isinstance(generation_metadata, list)
                    and index < len(generation_metadata)
                    and isinstance(generation_metadata[index], dict)
                ):
                    generation = generation_metadata[index]
                checkpoint.append(_prediction_row(row, response, generation))
            completed.update({row["id"]: row for row in checkpoint})
            append_jsonl(partial, checkpoint)
            atomic_write_json(
                metadata_path,
                _run_state(
                    desired_metadata,
                    completed=False,
                    prediction_count=len(completed),
                ),
            )

    ordered = [completed[row["id"]] for row in examples]
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    atomic_write_json(
        metadata_path,
        _run_state(
            desired_metadata, completed=True, prediction_count=len(ordered)
        ),
    )
    print(f"Saved {len(ordered)} VisuLogic predictions to {args.output}")


def _metric(flags: Iterable[bool]) -> dict[str, Any]:
    values = list(flags)
    correct = sum(values)
    return {
        "accuracy": correct / len(values) if values else None,
        "correct": correct,
        "total": len(values),
    }


def calculate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    category = {
        name: _metric(bool(row["correct"]) for row in rows if row["tag"] == name)
        for name in EXPECTED_CATEGORY_COUNTS
    }
    return {
        "overall": _metric(bool(row["correct"]) for row in rows),
        "category": category,
        "extraction_coverage": _metric(row["extraction"] is not None for row in rows),
    }


def paper_protocol_matches(metadata: dict[str, Any] | None) -> bool:
    if not isinstance(metadata, dict) or metadata.get("benchmark") != "VisuLogic":
        return False
    sampling = metadata.get("sampling")
    engine = metadata.get("engine")
    protocol = metadata.get("protocol")
    if (
        not isinstance(sampling, dict)
        or not isinstance(engine, dict)
        or not isinstance(protocol, dict)
    ):
        return False
    return (
        metadata.get("run_signature_sha256") == run_metadata_signature(metadata)
        and metadata.get("status") == "completed"
        and metadata.get("completed") is True
        and metadata.get("prediction_count") == EXPECTED_ROWS
        and sampling.get("enable_thinking") is False
        and sampling.get("temperature") == 0
        and sampling.get("top_p") == 1
        and sampling.get("top_k") == -1
        and sampling.get("min_p") == 0
        and sampling.get("presence_penalty") == 0
        and sampling.get("repetition_penalty") == 1
        and sampling.get("max_tokens") == 8192
        and sampling.get("seed") == 0
        and engine.get("max_model_len") == 32768
        and engine.get("min_pixels") == 64 * 28 * 28
        and engine.get("max_pixels") == 1280 * 28 * 28
        and engine.get("max_images_per_prompt") == 1
        and protocol.get("dataset_revision") == DATASET_REVISION
        and protocol.get("data_sha256") == DATA_SHA256
        and protocol.get("evaluator_revision") == EVALUATOR_REVISION
        and protocol.get("prompt_mode") == "official-paper-cot"
        and protocol.get("prompt_assembly") == PROMPT_ASSEMBLY
        and protocol.get("generation_profile") == CANONICAL_GENERATION_PROFILE
        and protocol.get("parser") == PARSER_NAME
        and protocol.get("parser_source") == PARSER_SOURCE
        and protocol.get("llm_extraction_fallback") is False
        and protocol.get("start_index") == 0
        and protocol.get("selected_count") == EXPECTED_ROWS
        and protocol.get("pinned_release") is True
    )


def paper_protocol_comparability(
    *,
    pinned_release: bool,
    complete_predictions: bool,
    paper_protocol: bool,
) -> tuple[bool, list[str]]:
    requirements = {
        "full_pinned_release": pinned_release,
        "complete_predictions": complete_predictions,
        "paper_cot_generation_protocol": paper_protocol,
    }
    missing = [name for name, satisfied in requirements.items() if not satisfied]
    return not missing, missing


def run_scoring(args: argparse.Namespace) -> None:
    root = args.data_root.resolve()
    data_path = _data_path(root, args.data_file)
    metadata_path = Path(str(args.predictions) + ".run.json")
    reject_path_aliases(
        data=data_path,
        predictions=args.predictions,
        prediction_metadata=metadata_path,
        output=args.output,
        metrics=args.metrics,
    )
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("VisuLogic predictions must be a non-empty JSON array")
    existing = [path for path in (args.output, args.metrics) if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Score output exists; use --overwrite: {existing[0]}")
    metadata = prediction_run_metadata(args.predictions)
    if metadata is not None and metadata.get("benchmark") != "VisuLogic":
        raise ValueError("Prediction metadata is not for VisuLogic")

    pinned_release = args.data_file is None
    examples = load_examples(root, args.data_file, include_labels=True)
    if pinned_release:
        _validate_pinned_transport(root, data_path)
        validate_official_statistics(examples, require_labels=True)
    truth = {row["id"]: row for row in examples}
    prediction_ids = [str(row.get("id")) for row in predictions if isinstance(row, dict)]
    if len(prediction_ids) != len(predictions):
        raise ValueError("Every VisuLogic prediction must be a JSON object with an ID")
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("VisuLogic predictions contain duplicate IDs")
    unknown = set(prediction_ids) - set(truth)
    if unknown:
        raise ValueError(f"VisuLogic predictions contain unknown IDs: {sorted(unknown)[:5]}")

    scored: list[dict[str, Any]] = []
    for identifier, prediction in zip(prediction_ids, predictions, strict=True):
        example = truth[identifier]
        response = str(
            prediction.get("response", prediction.get("prediction", ""))
        ).strip()
        row = _prediction_row(example, response)
        extraction, method = extract_answer_with_method(response)
        row["label"] = example["label"]
        row["extraction"] = extraction
        row["extractor"] = method
        row["correct"] = extraction == example["label"]
        scored.append(row)
    atomic_write_json(args.output, scored)

    metrics = calculate_metrics(scored)
    complete_predictions = (
        len(prediction_ids) == len(examples) and set(prediction_ids) == set(truth)
    )
    complete_extraction = all(row["extraction"] is not None for row in scored)
    paper_protocol = paper_protocol_matches(metadata)
    comparable, missing_requirements = paper_protocol_comparability(
        pinned_release=pinned_release,
        complete_predictions=complete_predictions,
        paper_protocol=paper_protocol,
    )
    metrics["prediction_coverage"] = {
        "coverage": len(prediction_ids) / len(examples) if examples else None,
        "submitted": len(prediction_ids),
        "expected": len(examples),
        "missing": sorted(set(truth) - set(prediction_ids)),
    }
    metrics["evaluation_protocol"] = {
        "benchmark": "VisuLogic",
        "scope": "full-1000",
        "metric": "exact multiple-choice accuracy",
        "answer_space": "A-D",
        "dataset_revision": DATASET_REVISION,
        "data_sha256": DATA_SHA256,
        "evaluator_revision": EVALUATOR_REVISION,
        "parser": PARSER_NAME,
        "parser_source": PARSER_SOURCE,
        "parser_precedence": ["last valid boxed answer", "last explicit answer phrase"],
        "llm_extraction_fallback": False,
        "parse_failures_counted_incorrect": True,
        "full_pinned_release": pinned_release,
        "predictions_complete": complete_predictions,
        "paper_cot_generation_protocol": paper_protocol,
        "complete_deterministic_extraction": complete_extraction,
        "official_comparable": False,
        "official_comparable_reason": (
            "The pinned standalone evaluator can invoke an LLM extraction fallback; "
            "this integration intentionally uses the benchmark-author VLMEvalKit "
            "deterministic exact-matching protocol."
        ),
        "paper_protocol_comparable": comparable,
        "paper_protocol_comparable_missing_requirements": missing_requirements,
    }
    metrics["inference_run"] = metadata
    atomic_write_json(args.metrics, metrics)
    overall = metrics["overall"]
    coverage = metrics["extraction_coverage"]
    print(
        f"VisuLogic accuracy: {overall['accuracy'] * 100:.2f}% "
        f"({overall['correct']}/{overall['total']}); extraction coverage: "
        f"{coverage['accuracy'] * 100:.2f}%"
    )


def run_validation(args: argparse.Namespace) -> None:
    root = args.data_root.resolve()
    data_path = _data_path(root, args.data_file)
    pinned_release = args.data_file is None
    archive_path: Path | None
    if pinned_release:
        archive_path = _validate_pinned_transport(root, data_path)
    elif args.images_archive is not None:
        archive_path = _archive_path(root, args.images_archive)
    else:
        archive_path = None
    reject_path_aliases(data=data_path, archive=archive_path, output=args.output)

    examples = load_examples(root, args.data_file, include_labels=True)
    if pinned_release:
        validate_official_statistics(examples, require_labels=True)
    expected_paths = [row["image_path"] for row in examples]
    archive_stats = None
    if archive_path is not None:
        archive_stats = inspect_images_archive(archive_path, expected_paths)
        if args.extract_images:
            extract_images_archive(archive_path, root, expected_paths)
    elif args.extract_images:
        raise ValueError("--extract-images requires --images-archive for custom data")
    image_stats = _validate_local_images(
        root, expected_paths, archive_path=archive_path
    )
    if archive_stats is not None and image_stats != archive_stats:
        raise ValueError("Extracted VisuLogic image statistics differ from the archive")
    if pinned_release:
        if image_stats["formats"] != EXPECTED_IMAGE_FORMATS:
            raise ValueError(
                f"VisuLogic image format counts differ from the pinned release: "
                f"{image_stats['formats']}"
            )
        if image_stats["decoded_bytes"] != EXPECTED_DECODED_IMAGE_BYTES:
            raise ValueError(
                "VisuLogic decoded image bytes differ from the pinned release: "
                f"{image_stats['decoded_bytes']}"
            )

    manifest = {
        "benchmark": "VisuLogic",
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_revision": DATASET_REVISION,
        "evaluator_repository": EVALUATOR_REPOSITORY,
        "evaluator_revision": EVALUATOR_REVISION,
        "rows": len(examples),
        "id_range": [examples[0]["id"], examples[-1]["id"]] if examples else [],
        "fields": ["id", "image_path", "question", "label", "tag"],
        "files": {
            "data.jsonl": {
                "size": data_path.stat().st_size,
                "sha256": sha256_file(data_path),
            },
            "images.zip": (
                {
                    "size": archive_path.stat().st_size,
                    "sha256": sha256_file(archive_path),
                }
                if archive_path is not None
                else None
            ),
        },
        "category_counts": {
            name: sum(row["tag"] == name for row in examples)
            for name in EXPECTED_CATEGORY_COUNTS
        },
        "label_counts": dict(sorted(Counter(row["label"] for row in examples).items())),
        "image_count": image_stats["count"],
        "image_formats_by_content": image_stats["formats"],
        "decoded_image_bytes": image_stats["decoded_bytes"],
        "images_extracted": True,
        "prompt_mode": "official-paper-cot",
        "prompt_assembly": PROMPT_ASSEMBLY,
        "generation_profile": CANONICAL_GENERATION_PROFILE,
        "metric": "exact multiple-choice accuracy",
        "parser": PARSER_NAME,
        "parser_source": PARSER_SOURCE,
        "llm_extraction_fallback": False,
        "official_comparable": False,
        "official_comparable_reason": (
            "The pinned standalone evaluator can invoke an LLM extraction fallback; "
            "this integration intentionally uses the benchmark-author VLMEvalKit "
            "deterministic exact-matching protocol."
        ),
        "paper_protocol_comparable": True,
        "paper_protocol_comparable_definition": (
            "Only a completed signed 1000-row run over the pinned release using the "
            "recorded Qwen prompt assembly and canonical generation profile."
        ),
        "license": "Apache-2.0",
    }
    atomic_write_json(args.output, manifest)
    print(f"Validated {len(examples)} VisuLogic rows and saved {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate VisuLogic predictions")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--data-file", type=Path)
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
        max_tokens=8192,
        seed=0,
        max_model_len=32768,
        min_pixels=64 * 28 * 28,
        max_pixels=1280 * 28 * 28,
        batch_size=16,
        max_images_per_prompt=1,
    )

    score = subparsers.add_parser("score", help="Score VisuLogic predictions")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument("--data-file", type=Path)
    score.add_argument("--overwrite", action="store_true")
    score.set_defaults(func=run_scoring)

    validate = subparsers.add_parser("validate", help="Validate pinned VisuLogic data")
    validate.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    validate.add_argument("--data-file", type=Path)
    validate.add_argument("--images-archive", type=Path)
    validate.add_argument("--extract-images", action="store_true")
    validate.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "manifest.json")
    validate.set_defaults(func=run_validation)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
