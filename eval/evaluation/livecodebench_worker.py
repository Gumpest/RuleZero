"""Internal streaming LiveCodeBench scorer launched by livecodebench_eval.py."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pickle
import sys
import zlib
from pathlib import Path
from typing import Any, Iterator


EVALUATION_DIR = Path(__file__).resolve().parent
OOD_EVAL_DIR = EVALUATION_DIR.parent
if str(OOD_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(OOD_EVAL_DIR))

from LiveCodeBench.download_data import load_manifest, verify_dataset  # noqa: E402
from livecodebench_eval import (  # noqa: E402
    BENCHMARK,
    N_SAMPLES,
    _validate_prediction_row,
    iter_jsonl,
    protocol_metadata,
)
from livecodebench_official.compute_code_generation_metrics import (  # noqa: E402
    evaluate_generations,
)
from livecodebench_official.pass_k_utils import compute_metrics_from_results  # noqa: E402


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler for legacy private-test strings; no globals or persistence."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"global lookup is forbidden: {module}.{name}")

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("persistent pickle IDs are forbidden")


def restricted_pickle_loads(payload: bytes) -> Any:
    handle = io.BytesIO(payload)
    value = RestrictedUnpickler(handle).load()
    if handle.read(1):
        raise pickle.UnpicklingError("trailing bytes after private-test pickle")
    return value


def decode_private_tests(value: str, *, shard_verified: bool) -> list[dict[str, Any]]:
    """Decode JSON or legacy compressed pickle only after full shard verification."""
    if not shard_verified:
        raise RuntimeError("Refusing to decode private tests before shard SHA-256 verification")
    if not isinstance(value, str):
        raise ValueError("private_test_cases must be a string")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        try:
            compressed = base64.b64decode(value.encode("ascii"), validate=True)
            pickled = zlib.decompress(compressed)
            serialized_json = restricted_pickle_loads(pickled)
        except (ValueError, UnicodeError, zlib.error, pickle.UnpicklingError) as exc:
            raise ValueError(f"Invalid encoded private_test_cases: {exc}") from exc
        if not isinstance(serialized_json, (str, bytes, bytearray)):
            raise ValueError("Restricted private-test pickle did not contain JSON text")
        decoded = json.loads(serialized_json)
    if not isinstance(decoded, list):
        raise ValueError("Decoded private_test_cases must be a list")
    return decoded


def decode_public_tests(value: str) -> list[dict[str, Any]]:
    if not isinstance(value, str):
        raise ValueError("public_test_cases must be a string")
    decoded = json.loads(value)
    if not isinstance(decoded, list):
        raise ValueError("Decoded public_test_cases must be a list")
    return decoded


def build_evaluation_sample(row: dict[str, Any], *, shard_verified: bool) -> dict[str, str]:
    public_tests = decode_public_tests(row.get("public_test_cases"))
    private_tests = decode_private_tests(
        row.get("private_test_cases"), shard_verified=shard_verified
    )
    metadata_raw = row.get("metadata")
    if not isinstance(metadata_raw, str):
        raise ValueError("metadata must be a JSON string")
    metadata = json.loads(metadata_raw)
    if not isinstance(metadata, dict):
        raise ValueError("Decoded metadata must be an object")
    inputs: list[Any] = []
    outputs: list[Any] = []
    for test in public_tests + private_tests:
        if not isinstance(test, dict) or "input" not in test or "output" not in test:
            raise ValueError("Every test case must contain input and output")
        inputs.append(test["input"])
        outputs.append(test["output"])
    return {
        "input_output": json.dumps(
            {
                "inputs": inputs,
                "outputs": outputs,
                "fn_name": metadata.get("func_name"),
            }
        )
    }


def iter_scoring_items(
    data_dir: Path, predictions: Path
) -> Iterator[tuple[int, str, dict[str, str], list[str]]]:
    """Stream verified shards and ordered predictions without retaining the dataset."""
    manifest = load_manifest()
    prediction_iterator = iter_jsonl(predictions)
    index = 0
    for entry in manifest["files"]:
        # verify_dataset() completed before this iterator starts. The manifest
        # includes only release_v5 shards and each was checked by size/SHA/rows.
        shard_path = data_dir / entry["name"]
        for row in iter_jsonl(shard_path):
            try:
                prediction = next(prediction_iterator)
            except StopIteration as exc:
                raise ValueError(f"Predictions ended before dataset row {index}") from exc
            _, predicted_question_id = _validate_prediction_row(prediction, index)
            dataset_question_id = row.get("question_id")
            if predicted_question_id != dataset_question_id:
                raise ValueError(
                    f"question_id mismatch at index {index}: "
                    f"{predicted_question_id} != {dataset_question_id}"
                )
            sample = build_evaluation_sample(row, shard_verified=True)
            yield index, predicted_question_id, sample, prediction["code_list"]
            index += 1
    try:
        extra = next(prediction_iterator)
    except StopIteration:
        extra = None
    if extra is not None:
        raise ValueError(f"Predictions contain extra row at index {index}")
    if index != manifest["total_rows"]:
        raise ValueError(f"Streamed {index} problems, expected {manifest['total_rows']}")


def _batches(iterator: Iterator[Any], size: int) -> Iterator[list[Any]]:
    batch: list[Any] = []
    for item in iterator:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=lambda item: item.item()))


def run(args: argparse.Namespace) -> None:
    sandboxed = os.getenv("LCB_SANDBOXED") == "1"
    unsafe_opt_in = os.getenv("ALLOW_UNSAFE_LOCAL_EXECUTION") == "1"
    if not sandboxed and not unsafe_opt_in:
        raise RuntimeError(
            "The scoring worker must be launched by livecodebench_eval.py in either "
            "Bubblewrap or declared local-execution mode."
        )
    manifest = load_manifest()
    # This completes full-file size, SHA-256, and row-count checks before the
    # first private_test_cases value reaches base64/zlib/restricted pickle.
    verify_dataset(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scored_path = args.output_dir / "scored.jsonl"
    metrics_path = args.output_dir / "metrics.json"
    compact_results: dict[int, list[list[int]]] = {}
    total = 0
    with scored_path.open("w", encoding="utf-8") as scored_handle:
        items = iter_scoring_items(args.data_dir, args.predictions)
        for batch in _batches(items, args.score_batch_size):
            samples = [item[2] for item in batch]
            generations = [item[3] for item in batch]
            results, metadata = evaluate_generations(
                samples,
                generations,
                debug=False,
                num_process_evaluate=args.workers,
                timeout=args.timeout,
            )
            for local_index, (global_index, question_id, _, _) in enumerate(batch):
                candidate_results = results[local_index]
                graded = [all(value > 0 for value in result) for result in candidate_results]
                if len(graded) != N_SAMPLES:
                    raise RuntimeError(
                        f"Official evaluator returned {len(graded)} grades at index {global_index}"
                    )
                compact_results[global_index] = [[1] if passed else [-1] for passed in graded]
                scored_row = {
                    "index": global_index,
                    "question_id": question_id,
                    "graded_list": graded,
                    "pass@1": sum(graded) / N_SAMPLES,
                    "metadata": _json_safe(metadata[local_index]),
                }
                scored_handle.write(json.dumps(scored_row, ensure_ascii=False) + "\n")
                total += 1
            scored_handle.flush()
            os.fsync(scored_handle.fileno())
            print(f"Scored {total}/{manifest['total_rows']} problems", flush=True)

    if total != manifest["total_rows"]:
        raise RuntimeError(f"Scored {total} problems, expected {manifest['total_rows']}")
    official_metrics = compute_metrics_from_results(compact_results, k_list=[1, 5])
    metrics = {
        "benchmark": BENCHMARK,
        "num_problems": total,
        "num_samples_per_problem": N_SAMPLES,
        "pass@1": float(official_metrics["pass@1"]),
        "pass@5": float(official_metrics["pass@5"]),
        "protocol": protocol_metadata(),
        "official_detail": _json_safe(official_metrics["detail"]),
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("--score-batch-size", type=int, required=True)
    args = parser.parse_args()
    if args.workers <= 0 or args.timeout <= 0 or args.score_batch_size <= 0:
        parser.error("worker, timeout, and score batch size must be positive")
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
