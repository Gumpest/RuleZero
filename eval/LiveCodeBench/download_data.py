#!/usr/bin/env python3
"""Download and verify the pinned LiveCodeBench release_v5 JSONL shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


SCRIPT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = SCRIPT_DIR / "manifest.json"
CHUNK_SIZE = 8 * 1024 * 1024
MAX_DOWNLOAD_ATTEMPTS = 7
RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}
DEFAULT_HF_ENDPOINT = "https://huggingface.co"
REQUIRED_FIELDS = (
    "question_title",
    "question_content",
    "platform",
    "question_id",
    "contest_id",
    "contest_date",
    "starter_code",
    "difficulty",
    "public_test_cases",
    "private_test_cases",
    "metadata",
)
ALLOWED_PLATFORMS = frozenset({"leetcode", "codeforces", "atcoder"})
ALLOWED_DIFFICULTIES = frozenset({"easy", "medium", "hard"})


@dataclass(frozen=True)
class FileSpec:
    name: str
    size: int
    sha256: str
    rows: int


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    names = [entry["name"] for entry in manifest["files"]]
    if names != ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl"]:
        raise ValueError(f"Unexpected release_v5 shard list in {path}: {names}")
    return manifest


def file_specs(manifest: dict) -> list[FileSpec]:
    return [FileSpec(**entry) for entry in manifest["files"]]


def sha256_and_rows(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    rows = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(CHUNK_SIZE)
            if not block:
                break
            digest.update(block)
            rows += block.count(b"\n")
    if path.stat().st_size and not _ends_with_newline(path):
        rows += 1
    return digest.hexdigest(), rows


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) == b"\n"


def verify_file(path: Path, spec: FileSpec) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing LiveCodeBench shard: {path}")
    actual_size = path.stat().st_size
    if actual_size != spec.size:
        raise ValueError(
            f"Size mismatch for {path.name}: expected {spec.size}, got {actual_size}"
        )
    actual_sha256, actual_rows = sha256_and_rows(path)
    if actual_sha256 != spec.sha256:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {spec.sha256}, got {actual_sha256}"
        )
    if actual_rows != spec.rows:
        raise ValueError(
            f"Row-count mismatch for {path.name}: expected {spec.rows}, got {actual_rows}"
        )


def verify_jsonl_schema(path: Path, spec: FileSpec, seen_question_ids: set[str]) -> None:
    """Validate public row structure without decoding either test-case field."""
    rows = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name} at line {line_number}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object in {path.name} at line {line_number}")
            missing = [field for field in REQUIRED_FIELDS if field not in row]
            if missing:
                raise ValueError(
                    f"Missing required fields in {path.name} at line {line_number}: {missing}"
                )
            non_strings = [field for field in REQUIRED_FIELDS if not isinstance(row[field], str)]
            if non_strings:
                raise ValueError(
                    f"Required fields must be strings in {path.name} at line {line_number}: "
                    f"{non_strings}"
                )
            question_id = row["question_id"]
            if not question_id:
                raise ValueError(f"Empty question_id in {path.name} at line {line_number}")
            if question_id in seen_question_ids:
                raise ValueError(f"Duplicate question_id across release_v5: {question_id}")
            seen_question_ids.add(question_id)
            if row["platform"] not in ALLOWED_PLATFORMS:
                raise ValueError(
                    f"Invalid platform in {path.name} at line {line_number}: {row['platform']}"
                )
            if row["difficulty"] not in ALLOWED_DIFFICULTIES:
                raise ValueError(
                    f"Invalid difficulty in {path.name} at line {line_number}: "
                    f"{row['difficulty']}"
                )
    if rows != spec.rows:
        raise ValueError(
            f"Schema pass row-count mismatch for {path.name}: expected {spec.rows}, got {rows}"
        )


def verify_dataset(data_dir: Path, manifest_path: Path = MANIFEST_PATH) -> list[Path]:
    manifest = load_manifest(manifest_path)
    specs = file_specs(manifest)
    paths: list[Path] = []
    seen_question_ids: set[str] = set()
    for spec in specs:
        path = data_dir / spec.name
        print(f"Verifying {path} ({spec.size} bytes)", flush=True)
        verify_file(path, spec)
        # The file hash is trusted before parsing any row. This pass validates
        # only top-level fields; private tests remain opaque strings.
        verify_jsonl_schema(path, spec, seen_question_ids)
        paths.append(path)
    if sum(spec.size for spec in specs) != manifest["total_size"]:
        raise ValueError("Manifest total_size does not match its shard entries")
    if sum(spec.rows for spec in specs) != manifest["total_rows"]:
        raise ValueError("Manifest total_rows does not match its shard entries")
    if len(seen_question_ids) != manifest["total_rows"]:
        raise ValueError(
            f"Expected {manifest['total_rows']} globally unique question IDs, "
            f"found {len(seen_question_ids)}"
        )
    return paths


def normalized_hf_endpoint() -> str:
    endpoint = os.getenv("HF_ENDPOINT", DEFAULT_HF_ENDPOINT).rstrip("/")
    if not endpoint:
        raise ValueError("HF_ENDPOINT must not be empty")
    return endpoint


def download_url(manifest: dict, name: str) -> str:
    repo = manifest["dataset_repo"]
    revision = manifest["dataset_revision"]
    return f"{normalized_hf_endpoint()}/datasets/{repo}/resolve/{revision}/{name}?download=true"


def _copy_response(response: BinaryIO, handle: BinaryIO) -> None:
    while True:
        block = response.read(CHUNK_SIZE)
        if not block:
            return
        handle.write(block)


def open_with_retries(request: urllib.request.Request) -> BinaryIO:
    """Open a download, honoring mirror throttling without losing `.part` data."""

    for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
        try:
            return urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP_STATUS or attempt == MAX_DOWNLOAD_ATTEMPTS:
                raise RuntimeError(
                    f"Download failed for {request.full_url}: HTTP {exc.code}"
                ) from exc
            retry_after = exc.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after is not None else 0.0
            except ValueError:
                delay = 0.0
            delay = min(60.0, max(delay, float(2 ** (attempt - 1))))
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == MAX_DOWNLOAD_ATTEMPTS:
                reason = getattr(exc, "reason", str(exc))
                raise RuntimeError(
                    f"Download failed for {request.full_url}: {reason}"
                ) from exc
            delay = min(60.0, float(2 ** (attempt - 1)))
        print(
            f"Download attempt {attempt}/{MAX_DOWNLOAD_ATTEMPTS} was throttled or failed; "
            f"retrying in {delay:g}s",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(delay)

    raise AssertionError("unreachable")


def download_one(data_dir: Path, manifest: dict, spec: FileSpec) -> None:
    destination = data_dir / spec.name
    part = data_dir / f"{spec.name}.part"
    if destination.is_file():
        try:
            verify_file(destination, spec)
            print(f"Already verified: {destination}")
            return
        except ValueError as exc:
            print(f"Existing file is invalid and will be replaced after a verified download: {exc}")

    data_dir.mkdir(parents=True, exist_ok=True)
    if part.exists() and part.stat().st_size > spec.size:
        part.unlink()
    offset = part.stat().st_size if part.exists() else 0
    if offset == spec.size:
        try:
            verify_file(part, spec)
        except ValueError:
            part.unlink()
            offset = 0
        else:
            os.replace(part, destination)
            print(f"Verified completed partial download: {destination}")
            return
    headers = {"User-Agent": "ARC-Zero-LiveCodeBench/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(download_url(manifest, spec.name), headers=headers)
    print(f"Downloading {spec.name}: resuming at byte {offset} of {spec.size}", flush=True)
    response = open_with_retries(request)

    with response:
        status = getattr(response, "status", response.getcode())
        if offset and status != 206:
            print("Server ignored the Range request; restarting this shard from byte 0.")
            offset = 0
        mode = "ab" if offset else "wb"
        with part.open(mode) as handle:
            _copy_response(response, handle)
            handle.flush()
            os.fsync(handle.fileno())

    verify_file(part, spec)
    os.replace(part, destination)
    print(f"Verified download: {destination}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=SCRIPT_DIR / "data")
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = load_manifest()
    if args.verify_only:
        verify_dataset(args.data_dir)
    else:
        for spec in file_specs(manifest):
            download_one(args.data_dir, manifest, spec)
        verify_dataset(args.data_dir)
    print(f"LiveCodeBench release_v5 verified: {manifest['total_rows']} problems")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
