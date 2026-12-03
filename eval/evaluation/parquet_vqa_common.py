"""Small helpers shared by the standalone Parquet VQA evaluators."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image


def parquet_paths(
    data_root: Path,
    pattern: str,
    data_files: Iterable[Path] | None = None,
) -> list[Path]:
    if isinstance(data_files, (str, Path)):
        paths = [Path(data_files).resolve()]
    elif data_files:
        paths = [Path(path).resolve() for path in data_files]
    else:
        paths = sorted((data_root / "data").glob(pattern))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Parquet file does not exist: {missing[0]}")
    if not paths:
        raise FileNotFoundError(
            f"No Parquet shards matching {pattern!r} under {data_root / 'data'}"
        )
    return paths


def parquet_columns(paths: list[Path]) -> set[str]:
    schemas = [set(pq.ParquetFile(path).schema_arrow.names) for path in paths]
    if any(schema != schemas[0] for schema in schemas[1:]):
        raise ValueError("Parquet shards do not have identical top-level columns")
    return schemas[0]


def iter_parquet_rows(
    paths: Iterable[Path],
    columns: list[str],
    *,
    batch_size: int = 64,
) -> Iterator[dict[str, Any]]:
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=columns, batch_size=batch_size):
            yield from batch.to_pylist()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def embedded_image_bytes(value: Any, *, example_id: str) -> bytes:
    if isinstance(value, dict):
        value = value.get("bytes")
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, bytearray):
        value = bytes(value)
    if isinstance(value, bytes):
        raw = value
    elif isinstance(value, str):
        try:
            raw = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValueError(f"Invalid base64 image for {example_id}") from error
    else:
        raise ValueError(f"Missing embedded image bytes for {example_id}")
    if not raw:
        raise ValueError(f"Empty embedded image for {example_id}")
    return raw


def image_extension(raw: bytes) -> str:
    if raw.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return ".webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    raise ValueError("Unsupported embedded image encoding")


def verify_image_bytes(raw: bytes, *, example_id: str) -> str:
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image_format = str(image.format or "unknown").lower()
            image.verify()
    except Exception as error:
        raise ValueError(f"Unreadable embedded image for {example_id}") from error
    return image_format


def safe_id(value: Any) -> str:
    identifier = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    if not identifier:
        raise ValueError(f"Invalid empty example ID: {value!r}")
    return identifier


def materialize_image(data_root: Path, example_id: str, value: Any) -> Path:
    raw = embedded_image_bytes(value, example_id=example_id)
    path = data_root / "images" / f"{safe_id(example_id)}{image_extension(raw)}"
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Materialized image differs from Parquet bytes: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path


def find_materialized_image(data_root: Path, example_id: str) -> Path:
    matches = sorted((data_root / "images").glob(f"{safe_id(example_id)}.*"))
    if len(matches) != 1 or not matches[0].is_file():
        raise FileNotFoundError(
            f"Expected one materialized image for {example_id!r}, found {len(matches)}. "
            f"Run {data_root / 'download_data.sh'} first."
        )
    return matches[0]


def select_rows(rows: list[dict[str, Any]], start: int, maximum: int) -> list[dict[str, Any]]:
    if start < 0:
        raise ValueError("--start-index must be non-negative")
    selected = rows[start:]
    return selected[:maximum] if maximum > 0 else selected


def metric(flags: Iterable[bool]) -> dict[str, Any]:
    values = list(flags)
    correct = sum(values)
    return {
        "accuracy": correct / len(values) if values else None,
        "correct": correct,
        "total": len(values),
    }

