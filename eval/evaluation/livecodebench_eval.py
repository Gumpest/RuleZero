"""Pinned LiveCodeBench release_v5 inference and official scoring entrypoint."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Iterator


EVALUATION_DIR = Path(__file__).resolve().parent
OOD_EVAL_DIR = EVALUATION_DIR.parent
if str(OOD_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(OOD_EVAL_DIR))

from LiveCodeBench.download_data import (  # noqa: E402
    load_manifest,
    verify_dataset,
)


BENCHMARK = "livecodebench_code_generation_lite_release_v5"
N_SAMPLES = 5
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20
MAX_TOKENS = 16_384
DEFAULT_MAX_MODEL_LEN = 131_072
DEFAULT_BATCH_SIZE = 8
ENABLE_THINKING = False
SYSTEM_PROMPT = (
    "You are an expert Python programmer. You will be given a question "
    "(problem specification) and will generate a correct Python program that "
    "matches the specification and passes all tests."
)
FORMAT_WITH_STARTER_CODE = (
    "You will use the following starter code to write the solution to the "
    "problem and enclose your code within delimiters."
)
FORMAT_WITHOUT_STARTER_CODE = (
    "Read the inputs from stdin solve the problem and write the answer to "
    "stdout (do not directly test on the sample inputs). Enclose your code "
    "within delimiters as follows. Ensure that when the python program runs, "
    "it reads the inputs, runs the algorithm and writes output to STDOUT."
)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def build_user_prompt(question_content: str, starter_code: str) -> str:
    """Return the generic upstream user prompt from commit 28fef95."""
    prompt = f"### Question:\n{question_content}\n\n"
    if starter_code:
        prompt += f"### Format: {FORMAT_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {FORMAT_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


def extract_last_fenced_code(model_output: str) -> str:
    """Reproduce upstream Generic extraction from commit 28fef95 exactly."""
    outputlines = model_output.split("\n")
    indexlines = [index for index, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL row in {path} at line {line_number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object in {path} at line {line_number}")
            yield row


def iter_inference_records(data_dir: Path) -> Iterator[dict[str, Any]]:
    """Project prompt-only fields one row at a time; never decode private tests."""
    manifest = load_manifest()
    index = 0
    for entry in manifest["files"]:
        for row in iter_jsonl(data_dir / entry["name"]):
            question_id = row.get("question_id")
            question_content = row.get("question_content")
            starter_code = row.get("starter_code", "")
            if not isinstance(question_id, str) or not question_id:
                raise ValueError(f"Problem {index} has an invalid question_id")
            if not isinstance(question_content, str):
                raise ValueError(f"Problem {index} has invalid question_content")
            if not isinstance(starter_code, str):
                raise ValueError(f"Problem {index} has invalid starter_code")
            yield {
                "index": index,
                "question_id": question_id,
                "question_title": row.get("question_title", ""),
                "system": SYSTEM_PROMPT,
                "user": build_user_prompt(question_content, starter_code),
            }
            index += 1
    if index != manifest["total_rows"]:
        raise ValueError(f"Expected {manifest['total_rows']} problems, streamed {index}")


def batched(records: Iterable[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    batch: list[dict[str, Any]] = []
    for record in records:
        batch.append(record)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


class LiveCodeBenchVLLMGenerator:
    """vLLM chat wrapper that preserves all ten candidates for every prompt."""

    def __init__(self, args: argparse.Namespace):
        from vllm import LLM, SamplingParams

        self.args = args
        self.llm = LLM(
            model=args.model_path,
            max_model_len=args.max_model_len,
            trust_remote_code=True,
            limit_mm_per_prompt={"image": 1},
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            enable_chunked_prefill=True,
            seed=args.seed,
            enforce_eager=args.enforce_eager,
        )
        self.sampling_params = SamplingParams(
            n=N_SAMPLES,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            max_tokens=MAX_TOKENS,
            seed=args.seed,
        )

    def generate(
        self, requests: list[dict[str, Any]]
    ) -> tuple[list[list[str]], list[list[dict[str, Any]]]]:
        messages = [
            [
                {"role": "system", "content": request["system"]},
                {"role": "user", "content": request["user"]},
            ]
            for request in requests
        ]
        # Keep n=5 in one SamplingParams request (not five repeated seeded calls),
        # while using Qwen's direct-response mode for this evaluation profile.
        outputs = self.llm.chat(
            messages,
            sampling_params=self.sampling_params,
            use_tqdm=True,
            chat_template_kwargs={"enable_thinking": ENABLE_THINKING},
        )
        if len(outputs) != len(requests):
            raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(requests)} prompts")
        all_texts: list[list[str]] = []
        all_metadata: list[list[dict[str, Any]]] = []
        for request_output in outputs:
            candidates = list(request_output.outputs)
            if len(candidates) != N_SAMPLES:
                raise RuntimeError(
                    f"vLLM returned {len(candidates)} candidates; protocol requires {N_SAMPLES}"
                )
            all_texts.append([candidate.text for candidate in candidates])
            metadata: list[dict[str, Any]] = []
            for candidate in candidates:
                stop_reason = getattr(candidate, "stop_reason", None)
                if stop_reason is not None and not isinstance(
                    stop_reason, (str, int, float, bool)
                ):
                    stop_reason = str(stop_reason)
                metadata.append(
                    {
                        "finish_reason": getattr(candidate, "finish_reason", None),
                        "stop_reason": stop_reason,
                        "output_tokens": len(getattr(candidate, "token_ids", ()) or ()),
                    }
                )
            all_metadata.append(metadata)
        return all_texts, all_metadata


def protocol_metadata() -> dict[str, Any]:
    manifest = load_manifest()
    return {
        "benchmark": BENCHMARK,
        "dataset_repo": manifest["dataset_repo"],
        "dataset_revision": manifest["dataset_revision"],
        "release": "release_v5",
        "upstream_commit": manifest["upstream_commit"],
        "prompt": "official_generic_system_and_user",
        "extraction": "upstream_last_two_fence_lines",
        "n": N_SAMPLES,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "max_tokens": MAX_TOKENS,
        "enable_thinking": ENABLE_THINKING,
    }


def _validate_prediction_row(row: dict[str, Any], expected_index: int) -> tuple[int, str]:
    if row.get("index") != expected_index:
        raise ValueError(
            f"Prediction row order mismatch: expected index {expected_index}, got {row.get('index')}"
        )
    question_id = row.get("question_id")
    if not isinstance(question_id, str) or not question_id:
        raise ValueError(f"Prediction {expected_index} has an invalid question_id")
    output_list = row.get("output_list")
    code_list = row.get("code_list")
    if not isinstance(output_list, list) or len(output_list) != N_SAMPLES:
        raise ValueError(f"Prediction {expected_index} must contain {N_SAMPLES} raw outputs")
    if not isinstance(code_list, list) or len(code_list) != N_SAMPLES:
        raise ValueError(f"Prediction {expected_index} must contain {N_SAMPLES} extracted programs")
    if not all(isinstance(value, str) for value in output_list + code_list):
        raise ValueError(f"Prediction {expected_index} candidates must all be strings")
    expected_codes = [extract_last_fenced_code(value) for value in output_list]
    if code_list != expected_codes:
        raise ValueError(f"Prediction {expected_index} code_list does not match strict extraction")
    return expected_index, question_id


def scan_prediction_file(path: Path, *, tolerate_trailing_partial: bool = False) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    if not path.exists():
        return rows
    mode = "r+b" if tolerate_trailing_partial else "rb"
    with path.open(mode) as handle:
        while True:
            start = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                if tolerate_trailing_partial:
                    handle.truncate(start)
                    break
                raise ValueError(f"Prediction file has an incomplete final line: {path}")
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                remainder = handle.read()
                if tolerate_trailing_partial and not remainder.strip():
                    handle.truncate(start)
                    break
                raise ValueError(f"Invalid prediction JSONL at row {len(rows)}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Prediction row {len(rows)} is not an object")
            rows.append(_validate_prediction_row(row, len(rows)))
    return rows


def _inference_run_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "protocol": protocol_metadata(),
        "model_path": str(Path(args.model_path).resolve()),
        "engine": {
            "tensor_parallel_size": args.tensor_parallel_size,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "enforce_eager": args.enforce_eager,
        },
        "created_unix_time": time.time(),
    }


def _resume_metadata_matches(existing: dict[str, Any], current: dict[str, Any]) -> bool:
    return (
        existing.get("protocol") == current.get("protocol")
        and existing.get("model_path") == current.get("model_path")
        and existing.get("engine") == current.get("engine")
    )


def run_inference(args: argparse.Namespace) -> None:
    manifest = load_manifest()
    verify_dataset(args.data_dir)
    output = args.output
    partial = Path(str(output) + ".partial.jsonl")
    metadata_path = Path(str(output) + ".run.json")
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if args.overwrite:
        output.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
    current_metadata = _inference_run_metadata(args)
    if output.exists():
        if not args.resume:
            raise FileExistsError(f"Output exists; use --resume or --overwrite: {output}")
        if not metadata_path.exists():
            raise ValueError(f"Cannot resume completed predictions without metadata: {metadata_path}")
        with metadata_path.open(encoding="utf-8") as handle:
            existing_metadata = json.load(handle)
        if not _resume_metadata_matches(existing_metadata, current_metadata):
            raise ValueError(
                "Refusing to resume completed predictions with different model, protocol, "
                "or engine settings"
            )
        rows = scan_prediction_file(output)
        if len(rows) != manifest["total_rows"]:
            raise ValueError(f"Completed prediction file has {len(rows)} rows, expected 880")
        print(f"Predictions already complete: {output}")
        return
    if partial.exists() and not args.resume:
        raise FileExistsError(f"Partial output exists; use --resume or --overwrite: {partial}")

    if args.resume and metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as handle:
            existing_metadata = json.load(handle)
        if not _resume_metadata_matches(existing_metadata, current_metadata):
            raise ValueError("Refusing to resume with different model, protocol, or engine settings")
    elif partial.exists():
        raise ValueError(f"Cannot resume partial predictions without metadata: {metadata_path}")
    else:
        atomic_write_json(metadata_path, current_metadata)

    completed = scan_prediction_file(partial, tolerate_trailing_partial=args.resume)
    completed_ids = [question_id for _, question_id in completed]
    if len(completed_ids) == manifest["total_rows"]:
        os.replace(partial, output)
        print(f"Recovered completed predictions: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    records = iter_inference_records(args.data_dir)
    for index, record in enumerate(records):
        if index >= len(completed_ids):
            records = itertools.chain((record,), records)
            break
        if completed_ids[index] != record["question_id"]:
            raise ValueError(
                f"Resume question_id mismatch at index {index}: "
                f"{completed_ids[index]} != {record['question_id']}"
            )
    else:
        records = iter(())

    generator = LiveCodeBenchVLLMGenerator(args)
    with partial.open("a", encoding="utf-8") as handle:
        for batch in batched(records, args.batch_size):
            raw_outputs, generation_metadata = generator.generate(batch)
            for request, outputs, metadata in zip(batch, raw_outputs, generation_metadata):
                row = {
                    "index": request["index"],
                    "question_id": request["question_id"],
                    "question_title": request["question_title"],
                    "output_list": outputs,
                    "code_list": [extract_last_fenced_code(value) for value in outputs],
                    "generation_metadata": metadata,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            print(f"Generated {batch[-1]['index'] + 1}/{manifest['total_rows']} problems", flush=True)

    rows = scan_prediction_file(partial)
    if len(rows) != manifest["total_rows"]:
        raise RuntimeError(f"Inference ended with {len(rows)} rows; expected {manifest['total_rows']}")
    os.replace(partial, output)
    print(f"Wrote {len(rows)} x {N_SAMPLES} candidates to {output}")


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def build_bwrap_command(
    bwrap: str,
    data_dir: Path,
    predictions: Path,
    staging_dir: Path,
    *,
    workers: int,
    timeout: int,
    score_batch_size: int,
) -> list[str]:
    """Build a fail-closed, no-network Bubblewrap worker command."""
    command = [
        bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--cap-drop",
        "ALL",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    mounted: list[Path] = []
    for candidate in (Path("/usr"), Path("/bin"), Path("/lib"), Path("/lib64")):
        # Keep the compatibility symlink paths mounted independently. Resolving
        # /lib or /lib64 into /usr and deduplicating it makes the ELF loader path
        # disappear inside the otherwise empty Bubblewrap root.
        if candidate.exists():
            command.extend(["--ro-bind", str(candidate), str(candidate)])
            mounted.append(candidate.resolve())
    for prefix in (Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve()):
        if not any(_path_is_within(prefix, root) for root in mounted):
            for parent in reversed(prefix.parents):
                if parent != Path("/") and not any(_path_is_within(parent, root) for root in mounted):
                    command.extend(["--dir", str(parent)])
            command.extend(["--ro-bind", str(prefix), str(prefix)])
            mounted.append(prefix)
    if Path("/etc/ld.so.cache").exists():
        command.extend(["--dir", "/etc", "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"])
    command.extend(
        [
            "--dir",
            "/work",
            "--dir",
            "/input",
            "--dir",
            "/output",
            "--ro-bind",
            str(EVALUATION_DIR),
            "/work/evaluation",
            "--ro-bind",
            str(OOD_EVAL_DIR / "LiveCodeBench"),
            "/work/LiveCodeBench",
            "--ro-bind",
            str(data_dir),
            "/work/data",
            "--ro-bind",
            str(predictions),
            "/input/predictions.jsonl",
            "--bind",
            str(staging_dir),
            "/output",
            "--chdir",
            "/work/evaluation",
            "--clearenv",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "TMPDIR",
            "/tmp",
            "--setenv",
            "PATH",
            "/usr/local/bin:/usr/bin:/bin",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "LCB_SANDBOXED",
            "1",
            str(Path(sys.executable).resolve()),
            "livecodebench_worker.py",
            "--data-dir",
            "/work/data",
            "--predictions",
            "/input/predictions.jsonl",
            "--output-dir",
            "/output",
            "--workers",
            str(workers),
            "--timeout",
            str(timeout),
            "--score-batch-size",
            str(score_batch_size),
        ]
    )
    return command


def _validate_scored_file(path: Path, expected_rows: int) -> None:
    count = 0
    for row in iter_jsonl(path):
        if row.get("index") != count:
            raise ValueError(f"Scored output index mismatch at row {count}")
        graded = row.get("graded_list")
        if (
            not isinstance(graded, list)
            or len(graded) != N_SAMPLES
            or not all(isinstance(value, bool) for value in graded)
        ):
            raise ValueError(f"Scored row {count} has an invalid graded_list")
        count += 1
    if count != expected_rows:
        raise ValueError(f"Scored output has {count} rows, expected {expected_rows}")


def _validate_metrics_file(path: Path, expected_rows: int) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        metrics = json.load(handle)
    if metrics.get("benchmark") != BENCHMARK or metrics.get("num_problems") != expected_rows:
        raise ValueError("Worker metrics identify the wrong benchmark or problem count")
    if metrics.get("num_samples_per_problem") != N_SAMPLES:
        raise ValueError("Worker metrics use the wrong candidate count")
    if metrics.get("protocol") != protocol_metadata():
        raise ValueError("Worker metrics use a different LiveCodeBench protocol")
    for key in ("pass@1", "pass@5"):
        value = metrics.get(key)
        if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"Worker metrics contain invalid {key}: {value}")
    return metrics


def print_score_summary(metrics: dict[str, Any]) -> None:
    print(
        "LiveCodeBench: "
        f"pass@1={float(metrics['pass@1']):.2%}, "
        f"pass@5={float(metrics['pass@5']):.2%}",
        flush=True,
    )


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def run_score(args: argparse.Namespace) -> None:
    manifest = load_manifest()
    execution_mode = os.getenv("ALLOW_UNSAFE_LOCAL_EXECUTION", "1")
    if execution_mode not in ("0", "1"):
        raise RuntimeError("ALLOW_UNSAFE_LOCAL_EXECUTION must be 0 or 1")
    unsafe = execution_mode == "1"
    bwrap = None if unsafe else shutil.which("bwrap")
    if not unsafe and bwrap is None:
        raise RuntimeError(
            "Bubblewrap (bwrap) is required for scoring and was not found. "
            "Install bwrap, or restore the default local execution mode with "
            "ALLOW_UNSAFE_LOCAL_EXECUTION=1."
        )
    verify_dataset(args.data_dir)
    prediction_rows = scan_prediction_file(args.predictions)
    if len(prediction_rows) != manifest["total_rows"]:
        raise ValueError(
            f"Official release_v5 scoring requires {manifest['total_rows']} predictions; "
            f"found {len(prediction_rows)}"
        )
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if args.resume and args.scored.exists() and args.metrics.exists():
        _validate_scored_file(args.scored, manifest["total_rows"])
        metrics = _validate_metrics_file(args.metrics, manifest["total_rows"])
        print_score_summary(metrics)
        return
    if not args.overwrite and not args.resume and (args.scored.exists() or args.metrics.exists()):
        raise FileExistsError("Score output exists; use --resume or --overwrite")

    args.scored.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lcb-score-", dir=args.scored.parent) as temp_name:
        staging = Path(temp_name).resolve()
        worker = EVALUATION_DIR / "livecodebench_worker.py"
        if unsafe:
            print(
                "WARNING: executing model code without Bubblewrap (default local scoring "
                "mode). Set ALLOW_UNSAFE_LOCAL_EXECUTION=0 to require Bubblewrap.",
                file=sys.stderr,
            )
            command = [
                sys.executable,
                str(worker),
                "--data-dir",
                str(args.data_dir.resolve()),
                "--predictions",
                str(args.predictions.resolve()),
                "--output-dir",
                str(staging),
                "--workers",
                str(args.workers),
                "--timeout",
                str(args.timeout),
                "--score-batch-size",
                str(args.score_batch_size),
            ]
            environment = os.environ.copy()
            environment["LCB_SANDBOXED"] = "0"
            environment["ALLOW_UNSAFE_LOCAL_EXECUTION"] = "1"
        else:
            assert bwrap is not None
            command = build_bwrap_command(
                bwrap,
                args.data_dir.resolve(),
                args.predictions.resolve(),
                staging,
                workers=args.workers,
                timeout=args.timeout,
                score_batch_size=args.score_batch_size,
            )
            environment = os.environ.copy()
        try:
            subprocess.run(command, check=True, env=environment)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"LiveCodeBench scoring worker exited with status {exc.returncode}") from exc
        staged_scored = staging / "scored.jsonl"
        staged_metrics = staging / "metrics.json"
        _validate_scored_file(staged_scored, manifest["total_rows"])
        metrics = _validate_metrics_file(staged_metrics, manifest["total_rows"])
        _atomic_copy(staged_scored, args.scored)
        _atomic_copy(staged_metrics, args.metrics)
    print_score_summary(metrics)


def add_engine_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=OOD_EVAL_DIR / "LiveCodeBench" / "data")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify", help="Verify the five pinned release_v5 shards")
    verify.add_argument("--data-dir", type=Path, default=OOD_EVAL_DIR / "LiveCodeBench" / "data")

    infer = subparsers.add_parser("infer", help="Generate ten candidates per problem with vLLM")
    add_engine_arguments(infer)

    score = subparsers.add_parser(
        "score", help="Run the official evaluator locally (or in Bubblewrap when requested)"
    )
    score.add_argument("--data-dir", type=Path, default=OOD_EVAL_DIR / "LiveCodeBench" / "data")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--scored", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    score.add_argument("--timeout", type=int, default=6)
    score.add_argument("--score-batch-size", type=int, default=8)
    score.add_argument("--resume", action="store_true")
    score.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "verify":
        verify_dataset(args.data_dir)
    elif args.command == "infer":
        run_inference(args)
    elif args.command == "score":
        if args.workers <= 0 or args.timeout <= 0 or args.score_batch_size <= 0:
            raise ValueError("--workers, --timeout, and --score-batch-size must be positive")
        run_score(args)
    else:  # pragma: no cover
        raise AssertionError(args.command)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
