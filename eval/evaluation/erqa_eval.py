#!/usr/bin/env python3
"""Pinned ERQA TFRecord validation, local vLLM inference, and scoring."""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

from choice_eval_common import extract_choice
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
    image_extension,
    metric,
    safe_id,
    select_rows,
    sha256_file,
    verify_image_bytes,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "ERQA"
DEFAULT_DATA_FILE = DEFAULT_DATA_ROOT / "data" / "erqa.tfrecord"
OFFICIAL_REPOSITORY = "embodiedreasoning/ERQA"
OFFICIAL_REVISION = "5bba488252c5b345a43335bfb9239b6bf12bd91c"
DATA_GIT_BLOB = "4ffb6604019b5f20b3428f8dd4cd2cb07e8cb6a8"
DATA_SHA256 = "1974f5e587eac144cc3ba325477477b8ad6a56c22ce4e419c34229520b4c93e2"
EXPECTED_FILE_SIZE = 91_402_921
EXPECTED_ROWS = 400
EXPECTED_IMAGES = 630
OFFICIAL_PROMPT_PROTOCOL = "official-question-unchanged-visual-indices-interleaving-v1"
OFFICIAL_PARSER = "erqa-period-stripped-case-insensitive-exact-choice-v1"


def _crc32c_table() -> tuple[int, ...]:
    values: list[int] = []
    for number in range(256):
        crc = number
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
        values.append(crc)
    return tuple(values)


_CRC32C_TABLE = _crc32c_table()


def _crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for value in data:
        crc = _CRC32C_TABLE[(crc ^ value) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _masked_crc32c(data: bytes) -> int:
    crc = _crc32c(data)
    return (((crc >> 15) | ((crc << 17) & 0xFFFFFFFF)) + 0xA282EAD8) & 0xFFFFFFFF


def iter_tfrecord(path: Path) -> Iterator[bytes]:
    """Read TFRecord records and verify both masked CRC32C checksums."""

    with path.open("rb") as handle:
        record_index = 0
        while True:
            length_bytes = handle.read(8)
            if not length_bytes:
                return
            if len(length_bytes) != 8:
                raise ValueError(f"Truncated ERQA TFRecord length at record {record_index}")
            length_crc_bytes = handle.read(4)
            if len(length_crc_bytes) != 4:
                raise ValueError(f"Truncated ERQA TFRecord length CRC at record {record_index}")
            expected_length_crc = struct.unpack("<I", length_crc_bytes)[0]
            if _masked_crc32c(length_bytes) != expected_length_crc:
                raise ValueError(f"ERQA TFRecord length CRC mismatch at record {record_index}")
            length = struct.unpack("<Q", length_bytes)[0]
            payload = handle.read(length)
            data_crc_bytes = handle.read(4)
            if len(payload) != length or len(data_crc_bytes) != 4:
                raise ValueError(f"Truncated ERQA TFRecord payload at record {record_index}")
            expected_data_crc = struct.unpack("<I", data_crc_bytes)[0]
            if _masked_crc32c(payload) != expected_data_crc:
                raise ValueError(f"ERQA TFRecord data CRC mismatch at record {record_index}")
            yield payload
            record_index += 1


def _read_varint(data: bytes, position: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while position < len(data) and shift < 70:
        byte = data[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, position
        shift += 7
    raise ValueError("Invalid or truncated protobuf varint")


def _protobuf_fields(data: bytes) -> Iterator[tuple[int, int, int | bytes]]:
    position = 0
    while position < len(data):
        tag, position = _read_varint(data, position)
        field_number, wire_type = tag >> 3, tag & 7
        if not field_number:
            raise ValueError("Invalid protobuf field number 0")
        if wire_type == 0:
            value, position = _read_varint(data, position)
        elif wire_type == 1:
            end = position + 8
            if end > len(data):
                raise ValueError("Truncated protobuf fixed64 field")
            value, position = data[position:end], end
        elif wire_type == 2:
            length, position = _read_varint(data, position)
            end = position + length
            if end > len(data):
                raise ValueError("Truncated protobuf length-delimited field")
            value, position = data[position:end], end
        elif wire_type == 5:
            end = position + 4
            if end > len(data):
                raise ValueError("Truncated protobuf fixed32 field")
            value, position = data[position:end], end
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")
        yield field_number, wire_type, value


def _single_message(data: bytes, field_number: int, context: str) -> bytes:
    matches = [
        value
        for number, wire, value in _protobuf_fields(data)
        if number == field_number and wire == 2 and isinstance(value, bytes)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {context} message, found {len(matches)}")
    return matches[0]


def _parse_feature(data: bytes) -> list[bytes] | list[int]:
    kinds = list(_protobuf_fields(data))
    if len(kinds) != 1:
        raise ValueError("TensorFlow Feature must contain exactly one value-list kind")
    kind, wire, payload = kinds[0]
    if wire != 2 or not isinstance(payload, bytes) or kind not in (1, 3):
        raise ValueError(f"Unsupported TensorFlow Feature kind: field={kind}, wire={wire}")
    if kind == 1:
        return [
            value
            for number, item_wire, value in _protobuf_fields(payload)
            if number == 1 and item_wire == 2 and isinstance(value, bytes)
        ]
    values: list[int] = []
    for number, item_wire, value in _protobuf_fields(payload):
        if number != 1:
            continue
        if item_wire == 0 and isinstance(value, int):
            values.append(value)
        elif item_wire == 2 and isinstance(value, bytes):
            position = 0
            while position < len(value):
                integer, position = _read_varint(value, position)
                values.append(integer)
        else:
            raise ValueError("Unsupported TensorFlow Int64List encoding")
    return values


def parse_tf_example(payload: bytes) -> dict[str, list[bytes] | list[int]]:
    features_message = _single_message(payload, 1, "tensorflow.Example.features")
    result: dict[str, list[bytes] | list[int]] = {}
    for number, wire, entry in _protobuf_fields(features_message):
        if number != 1 or wire != 2 or not isinstance(entry, bytes):
            continue
        key = _single_message(entry, 1, "tensorflow.Features map key").decode("utf-8")
        feature = _single_message(entry, 2, "tensorflow.Features map value")
        if key in result:
            raise ValueError(f"Duplicate TensorFlow Example feature: {key}")
        result[key] = _parse_feature(feature)
    return result


def _decode_one(features: dict[str, list[bytes] | list[int]], key: str) -> str:
    values = features.get(key)
    if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], bytes):
        raise ValueError(f"ERQA feature {key!r} must contain one byte string")
    return values[0].decode("utf-8")


def load_examples(data_file: Path, *, include_images: bool = False) -> list[dict[str, Any]]:
    if not data_file.is_file():
        raise FileNotFoundError(f"ERQA TFRecord does not exist: {data_file}")
    examples: list[dict[str, Any]] = []
    for index, payload in enumerate(iter_tfrecord(data_file)):
        features = parse_tf_example(payload)
        question = _decode_one(features, "question").strip()
        answer = _decode_one(features, "answer").strip().upper()
        if answer not in "ABCD" or len(answer) != 1 or not question:
            raise ValueError(f"Invalid ERQA question or answer at record {index}")
        raw_types = features.get("question_type", [])
        if not isinstance(raw_types, list) or any(not isinstance(value, bytes) for value in raw_types):
            raise ValueError(f"Invalid ERQA question_type at record {index}")
        question_types = [value.decode("utf-8").strip() for value in raw_types]
        question_type = question_types[0] if question_types else "Unknown"
        visual_indices = features.get("visual_indices", [])
        images = features.get("image/encoded", [])
        if (
            not isinstance(visual_indices, list)
            or any(not isinstance(value, int) for value in visual_indices)
            or not isinstance(images, list)
            or any(not isinstance(value, bytes) for value in images)
            or not images
            or (visual_indices and len(visual_indices) != len(images))
            or any(value < 0 for value in visual_indices)
        ):
            raise ValueError(f"Invalid ERQA image/visual-index features at record {index}")
        row: dict[str, Any] = {
            "id": f"erqa-{index:04d}",
            "question": question,
            "answer": answer,
            "question_type": question_type,
            "question_types": question_types,
            "visual_indices": list(visual_indices),
            "image_count": len(images),
        }
        if include_images:
            row["images"] = list(images)
        examples.append(row)
    return examples


def _data_file(args: argparse.Namespace) -> Path:
    return (args.data_file or (args.data_root / "data" / "erqa.tfrecord")).resolve()


def git_blob_oid(path: Path) -> str:
    digest = hashlib.sha1()
    digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_official_file(path: Path) -> None:
    if path.stat().st_size != EXPECTED_FILE_SIZE:
        raise ValueError(
            f"ERQA file size mismatch: expected {EXPECTED_FILE_SIZE}, got {path.stat().st_size}"
        )
    actual = git_blob_oid(path)
    if actual != DATA_GIT_BLOB:
        raise ValueError(f"ERQA Git blob mismatch: expected {DATA_GIT_BLOB}, got {actual}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != DATA_SHA256:
        raise ValueError(
            f"ERQA SHA-256 mismatch: expected {DATA_SHA256}, got {actual_sha256}"
        )


def _selection_fingerprint(examples: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for example in examples:
        digest.update(str(example["id"]).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _data_identity(path: Path, root: Path, *, official: bool) -> dict[str, Any]:
    if official:
        name = "data/erqa.tfrecord"
    else:
        try:
            name = str(path.relative_to(root))
        except ValueError:
            name = str(path)
    return {
        "path": name,
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
        "git_blob_oid": git_blob_oid(path),
    }


def _run_contract(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        key: metadata.get(key)
        for key in ("benchmark", "model_path", "sampling", "engine", "protocol")
    }


def _image_cache_path(data_root: Path, image_id: str, raw: bytes) -> Path:
    image_dir = data_root / "images"
    if image_dir.is_symlink() or (image_dir.exists() and not image_dir.is_dir()):
        raise ValueError(f"Unsafe ERQA image directory: {image_dir}")
    return image_dir / f"{safe_id(image_id)}{image_extension(raw)}"


def _materialized_image_matches(data_root: Path, image_id: str, raw: bytes) -> bool:
    path = _image_cache_path(data_root, image_id, raw)
    if path.is_symlink():
        raise ValueError(f"Unsafe ERQA materialized image path: {path}")
    if not path.exists():
        return False
    if not path.is_file():
        raise ValueError(f"Unsafe ERQA materialized image path: {path}")
    if path.read_bytes() != raw:
        raise ValueError(f"Materialized ERQA image differs from TFRecord bytes: {path}")
    return True


def _materialize_image(data_root: Path, image_id: str, raw: bytes) -> Path:
    path = _image_cache_path(data_root, image_id, raw)
    image_dir = path.parent
    if _materialized_image_matches(data_root, image_id, raw):
        return path
    image_dir.mkdir(parents=True, exist_ok=True)
    if image_dir.is_symlink() or not image_dir.is_dir():
        raise ValueError(f"Unsafe ERQA image directory: {image_dir}")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=image_dir,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def _image_paths(data_root: Path, example: dict[str, Any]) -> list[Path]:
    return [
        _materialize_image(data_root, f"{example['id']}-image-{index}", raw)
        for index, raw in enumerate(example["images"], start=1)
    ]


def build_content(data_root: Path, example: dict[str, Any]) -> list[dict[str, Any]]:
    paths = _image_paths(data_root, example)
    indices = list(example["visual_indices"])
    question = str(example["question"])
    content: list[dict[str, Any]] = []
    if not indices or all(index == 0 for index in indices):
        content.extend({"type": "image_path", "path": path} for path in paths)
        content.append({"type": "text", "text": question})
    else:
        last_position = 0
        for path, position in sorted(zip(paths, indices, strict=True), key=lambda item: item[1]):
            if position == 0:
                content.append({"type": "image_path", "path": path})
            elif position <= len(question):
                segment = question[last_position:position]
                if segment:
                    content.append({"type": "text", "text": segment})
                content.append({"type": "image_path", "path": path})
                last_position = position
            else:
                content.append({"type": "image_path", "path": path})
        if last_position < len(question):
            content.append({"type": "text", "text": question[last_position:]})
        if not content:
            content.append({"type": "text", "text": question})
            content.extend({"type": "image_path", "path": path} for path in paths)
    return content


def _prediction_row(example: dict[str, Any], response: Any) -> dict[str, Any]:
    return {
        "id": example["id"],
        "question": example["question"],
        "question_type": example["question_type"],
        "image_count": example["image_count"],
        "visual_indices": example["visual_indices"],
        "response": str(response).strip(),
    }


def _load_prediction_rows(value: Any, source: str) -> dict[str, dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError(f"ERQA {source} must be a JSON array")
    rows: dict[str, dict[str, Any]] = {}
    for raw in value:
        if not isinstance(raw, dict):
            raise ValueError(f"ERQA {source} rows must be JSON objects")
        identifier = raw.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"ERQA {source} row has an invalid id")
        if identifier in rows:
            raise ValueError(f"ERQA {source} contains duplicate id {identifier!r}")
        if not isinstance(raw.get("response"), str):
            raise ValueError(f"ERQA {source} row {identifier!r} has no string response")
        rows[identifier] = raw
    return rows


def _inference_protocol(
    args: argparse.Namespace,
    examples: list[dict[str, Any]],
    data_file: Path,
    root: Path,
) -> dict[str, Any]:
    official_data = args.data_file is None
    return {
        "official_repository": OFFICIAL_REPOSITORY,
        "official_revision": OFFICIAL_REVISION,
        "published_rows": EXPECTED_ROWS,
        "selected_count": len(examples),
        "start_index": args.start_index,
        "max_samples": args.max_samples,
        "selection_sha256": _selection_fingerprint(examples),
        "full_release_selected": (
            official_data and args.start_index == 0 and len(examples) == EXPECTED_ROWS
        ),
        "data_identity": _data_identity(data_file, root, official=official_data),
        "prompt": OFFICIAL_PROMPT_PROTOCOL,
        "parser": OFFICIAL_PARSER,
        "labels_loaded_during_inference": True,
        "prediction_contains_images": False,
        "prediction_contains_reference_answers": False,
        "primary_metric": "exact multiple-choice accuracy",
    }


def _validate_scoring_metadata(
    metadata: dict[str, Any],
    predictions: dict[str, dict[str, Any]],
    examples: list[dict[str, Any]],
    data_file: Path,
    root: Path,
    *,
    official_data: bool,
) -> bool:
    if metadata.get("benchmark") != "ERQA":
        raise ValueError("Prediction metadata is not for ERQA")
    if not isinstance(metadata.get("model_path"), str) or not metadata["model_path"]:
        raise ValueError("ERQA prediction metadata has no model path")
    if not isinstance(metadata.get("sampling"), dict) or not isinstance(
        metadata.get("engine"), dict
    ):
        raise ValueError("ERQA prediction metadata has an invalid generation contract")
    sampling = metadata["sampling"]
    if sampling.get("temperature") != 0 or sampling.get("enable_thinking") is not False:
        raise ValueError("ERQA prediction metadata does not use official greedy non-thinking inference")
    protocol = metadata.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("ERQA prediction protocol metadata must be an object")
    state = metadata.get("run_state")
    if not isinstance(state, dict) or state.get("completed") is not True:
        raise ValueError("Refusing to score an incomplete ERQA run")
    if state.get("prediction_count") != len(predictions):
        raise ValueError("ERQA prediction count disagrees with completed run metadata")

    start = protocol.get("start_index")
    maximum = protocol.get("max_samples")
    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or start < 0
        or not isinstance(maximum, int)
        or isinstance(maximum, bool)
        or maximum == 0
        or maximum < -1
    ):
        raise ValueError("ERQA prediction metadata has an invalid selection")
    selected = select_rows(examples, start, maximum)
    selected_ids = [row["id"] for row in selected]
    if list(predictions) != selected_ids:
        raise ValueError("ERQA predictions do not match the run metadata selection")

    expected = {
        "official_repository": OFFICIAL_REPOSITORY,
        "official_revision": OFFICIAL_REVISION,
        "published_rows": EXPECTED_ROWS,
        "selected_count": len(selected),
        "start_index": start,
        "max_samples": maximum,
        "selection_sha256": _selection_fingerprint(selected),
        "full_release_selected": (
            official_data and start == 0 and len(selected) == EXPECTED_ROWS
        ),
        "data_identity": _data_identity(data_file, root, official=official_data),
        "prompt": OFFICIAL_PROMPT_PROTOCOL,
        "parser": OFFICIAL_PARSER,
        "labels_loaded_during_inference": True,
        "prediction_contains_images": False,
        "prediction_contains_reference_answers": False,
        "primary_metric": "exact multiple-choice accuracy",
    }
    for key, expected_value in expected.items():
        if protocol.get(key) != expected_value:
            raise ValueError(f"ERQA prediction metadata mismatch for protocol.{key}")
    return True


def run_inference(args: argparse.Namespace) -> None:
    if args.enable_thinking or not args.disable_thinking:
        raise ValueError("ERQA direct-choice inference requires --disable-thinking")
    if args.temperature != 0:
        raise ValueError("ERQA direct-choice inference requires greedy decoding (--temperature 0)")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if args.max_samples == 0 or args.max_samples < -1:
        raise ValueError("--max-samples must be -1 or a positive integer")
    root = args.data_root.resolve()
    data_file = _data_file(args)
    if args.data_file is None:
        verify_official_file(data_file)
    all_examples = load_examples(data_file, include_images=True)
    if args.data_file is None and len(all_examples) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} ERQA records, got {len(all_examples)}")
    examples = select_rows(all_examples, args.start_index, args.max_samples)
    if not examples:
        raise ValueError("ERQA selection is empty")

    partial = Path(str(args.output) + ".partial.jsonl")
    metadata_path = Path(str(args.output) + ".run.json")
    for path, description in (
        (args.output, "prediction output"),
        (partial, "partial prediction"),
        (metadata_path, "run metadata"),
    ):
        if path.is_symlink():
            raise ValueError(f"Refusing unsafe ERQA {description} path: {path}")
    partial = validate_output_policy(args.output, args.resume, args.overwrite)
    if partial.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(
            f"Partial output exists; use --resume or --overwrite: {partial}"
        )
    if args.overwrite:
        metadata_path.unlink(missing_ok=True)

    protocol = _inference_protocol(args, examples, data_file, root)
    desired_metadata = inference_run_metadata(
        args, benchmark="ERQA", protocol=protocol
    )
    desired_metadata["run_state"] = {"completed": False, "prediction_count": 0}
    if metadata_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"Run metadata exists; use --resume or --overwrite: {metadata_path}"
            )
        previous_metadata = read_json(metadata_path)
        if not isinstance(previous_metadata, dict):
            raise ValueError("ERQA run metadata must be a JSON object")
        if _run_contract(previous_metadata) != _run_contract(desired_metadata):
            raise ValueError(
                "Refusing to resume ERQA with a different model, data, selection, "
                "prompt, or generation profile"
            )
    elif args.resume and (args.output.exists() or partial.exists()):
        raise ValueError("Refusing to resume ERQA predictions without run metadata")
    atomic_write_json(metadata_path, desired_metadata)

    selected = {row["id"]: row for row in examples}
    completed: dict[str, dict[str, Any]] = {}

    def add_saved(saved: dict[str, Any]) -> None:
        identifier = str(saved.get("id"))
        if identifier not in selected:
            raise ValueError(f"Resume file contains ERQA ID outside this run: {identifier}")
        canonical = _prediction_row(selected[identifier], saved["response"])
        if identifier in completed and completed[identifier] != canonical:
            raise ValueError(f"Conflicting resumed ERQA prediction for ID {identifier}")
        completed[identifier] = canonical

    if args.resume and args.output.exists():
        for row in _load_prediction_rows(read_json(args.output), "prediction output").values():
            add_saved(row)
    if args.resume and partial.exists():
        for row in _load_prediction_rows(
            read_jsonl_tolerant(partial), "partial prediction output"
        ).values():
            add_saved(row)
    pending = [row for row in examples if row["id"] not in completed]
    print(f"ERQA: total={len(examples)} completed={len(completed)} pending={len(pending)}")
    if pending:
        generator = VLLMChatGenerator(args)
        for batch in batched(pending, args.batch_size):
            requests = [{"prompt": "", "content": build_content(root, row)} for row in batch]
            responses = generator.generate(requests)
            if len(responses) != len(batch):
                raise ValueError("vLLM returned the wrong number of ERQA responses")
            checkpoint = [
                _prediction_row(row, response)
                for row, response in zip(batch, responses, strict=True)
            ]
            completed.update({row["id"]: row for row in checkpoint})
            append_jsonl(partial, checkpoint)
            desired_metadata["run_state"] = {
                "completed": False,
                "prediction_count": len(completed),
            }
            atomic_write_json(metadata_path, desired_metadata)
    ordered = [completed[row["id"]] for row in examples]
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    desired_metadata["run_state"] = {
        "completed": True,
        "prediction_count": len(ordered),
    }
    atomic_write_json(metadata_path, desired_metadata)
    print(f"Saved {len(ordered)} ERQA predictions to {args.output}")


def _extract(response: Any, mode: str) -> str | None:
    if mode == "official":
        value = str(response).replace(".", "").strip().upper()
        return value if len(value) == 1 and value in "ABCD" else None
    return extract_choice(response, "ABCD")


def calculate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    question_types = sorted({str(row["question_type"]) for row in rows})
    return {
        "overall": metric(bool(row["correct"]) for row in rows),
        "image_count": {
            "single": metric(bool(row["correct"]) for row in rows if row["image_count"] == 1),
            "multi": metric(bool(row["correct"]) for row in rows if row["image_count"] > 1),
        },
        "question_type": {
            question_type: metric(
                bool(row["correct"])
                for row in rows
                if row["question_type"] == question_type
            )
            for question_type in question_types
        },
        "extraction_coverage": metric(row["extraction"] is not None for row in rows),
    }


def _reject_score_path_aliases(predictions: Path, output: Path, metrics: Path) -> None:
    resolved = [path.resolve(strict=False) for path in (predictions, output, metrics)]
    if len(set(resolved)) != 3:
        raise ValueError("Predictions, scored output, and metrics must be distinct paths")


def run_scoring(args: argparse.Namespace) -> None:
    _reject_score_path_aliases(args.predictions, args.output, args.metrics)
    for path in (args.output, args.metrics):
        if (path.exists() or path.is_symlink()) and not args.overwrite:
            raise FileExistsError(f"Score output exists; use --overwrite: {path}")
    predictions = _load_prediction_rows(read_json(args.predictions), "predictions")
    if not predictions:
        raise ValueError("ERQA predictions must be a non-empty JSON array")
    metadata = prediction_run_metadata(args.predictions)
    root = args.data_root.resolve()
    data_file = _data_file(args)
    if args.data_file is None:
        verify_official_file(data_file)
    examples = load_examples(data_file)
    truth = {row["id"]: row for row in examples}
    unknown = set(predictions) - set(truth)
    if unknown:
        raise ValueError(f"ERQA predictions contain unknown IDs: {sorted(unknown)[:5]}")
    missing = set(truth) - set(predictions)
    if missing and not args.allow_partial:
        raise ValueError(
            f"ERQA predictions are missing {len(missing)} rows; "
            "use --allow-partial only for an explicitly labelled diagnostic"
        )
    metadata_matches = False
    if metadata is not None:
        metadata_matches = _validate_scoring_metadata(
            metadata,
            predictions,
            examples,
            data_file,
            root,
            official_data=args.data_file is None,
        )
    scored: list[dict[str, Any]] = []
    for identifier, prediction in predictions.items():
        example = truth[identifier]
        response = prediction["response"].strip()
        row = _prediction_row(example, response)
        row["answer"] = example["answer"]
        row["extraction"] = _extract(response, args.parse_mode)
        row["correct"] = row["extraction"] == row["answer"]
        scored.append(row)
    atomic_write_json(args.output, scored)
    metrics = calculate_metrics(scored)
    complete = (
        args.data_file is None
        and len(scored) == EXPECTED_ROWS
        and set(predictions) == set(truth)
        and len(truth) == EXPECTED_ROWS
    )
    metrics["evaluation_protocol"] = {
        "benchmark": "ERQA",
        "primary_metric": "exact multiple-choice accuracy",
        "parse_mode": args.parse_mode,
        "official_dataset_complete": complete,
        "run_metadata_verified": metadata_matches,
        "official_comparable": (
            complete and metadata_matches and args.parse_mode == "official"
        ),
        "requires_llm_judge": False,
        "official_revision": OFFICIAL_REVISION,
    }
    metrics["inference_run"] = metadata
    atomic_write_json(args.metrics, metrics)
    overall = metrics["overall"]
    print(f"ERQA accuracy: {overall['accuracy'] * 100:.2f}% ({overall['correct']}/{overall['total']})")


def run_validation(args: argparse.Namespace) -> None:
    path = _data_file(args)
    if args.require_official or args.data_file is None:
        verify_official_file(path)
    examples = load_examples(path, include_images=True)
    if (args.require_official or args.data_file is None) and len(examples) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} ERQA records, got {len(examples)}")
    image_formats: Counter[str] = Counter()
    image_hashes: set[str] = set()
    image_count = 0
    materialized_image_count = 0
    decoded_bytes = 0
    root = args.data_root.resolve()
    for row in examples:
        for index, raw in enumerate(row["images"], start=1):
            image_id = f"{row['id']}-image-{index}"
            decoded_bytes += len(raw)
            image_count += 1
            image_hashes.add(hashlib.sha256(raw).hexdigest())
            image_extension(raw)
            image_formats[verify_image_bytes(raw, example_id=image_id)] += 1
            if args.materialize_images:
                _materialize_image(root, image_id, raw)
                materialized_image_count += 1
            elif _materialized_image_matches(root, image_id, raw):
                materialized_image_count += 1
    if (args.require_official or args.data_file is None) and image_count != EXPECTED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_IMAGES} ERQA images, got {image_count}")
    manifest = {
        "benchmark": "ERQA",
        "official_repository": OFFICIAL_REPOSITORY,
        "official_revision": OFFICIAL_REVISION,
        "data_file": str(path.relative_to(args.data_root.resolve())) if path.is_relative_to(args.data_root.resolve()) else str(path),
        "file_size": path.stat().st_size,
        "git_blob_oid": git_blob_oid(path),
        "sha256": sha256_file(path),
        "rows": len(examples),
        "images": image_count,
        "unique_images_by_sha256": len(image_hashes),
        "decoded_image_bytes": decoded_bytes,
        "image_formats": dict(sorted(image_formats.items())),
        "image_count_distribution": dict(sorted(Counter(row["image_count"] for row in examples).items())),
        "question_type_counts": dict(sorted(Counter(row["question_type"] for row in examples).items())),
        "question_tag_counts": dict(
            sorted(Counter(tag for row in examples for tag in row["question_types"]).items())
        ),
        "answer_counts": dict(sorted(Counter(row["answer"] for row in examples).items())),
        "tfrecord_crc32c_verified": True,
        "images_materialized": materialized_image_count == image_count,
        "materialized_images": materialized_image_count,
        "primary_metric": "exact multiple-choice accuracy",
        "license": "CC BY 4.0",
    }
    atomic_write_json(args.output, manifest)
    print(f"Validated {len(examples)} ERQA records / {image_count} images and saved {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    infer = subparsers.add_parser("infer", help="Generate ERQA predictions")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--data-file", type=Path)
    infer.set_defaults(
        func=run_inference,
        enable_thinking=False,
        disable_thinking=True,
        temperature=0.0,
        max_tokens=64,
        max_model_len=65536,
        batch_size=16,
        max_images_per_prompt=16,
    )
    score = subparsers.add_parser("score", help="Score ERQA predictions")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument("--data-file", type=Path)
    score.add_argument("--parse-mode", choices=("official", "robust"), default="official")
    score.add_argument("--allow-partial", action="store_true")
    score.add_argument("--overwrite", action="store_true")
    score.set_defaults(func=run_scoring)
    validate = subparsers.add_parser("validate", help="Validate ERQA TFRecord data")
    validate.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    validate.add_argument("--data-file", type=Path)
    validate.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "manifest.json")
    validate.add_argument("--require-official", action="store_true")
    validate.add_argument("--materialize-images", action="store_true")
    validate.set_defaults(func=run_validation)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
