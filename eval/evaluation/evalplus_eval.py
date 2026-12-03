"""Pinned HumanEval+ and MBPP+ inference and official EvalPlus scoring.

Inference produces one raw chat response per task. Scoring is deliberately a
separate command: it applies EvalPlus's official tree-sitter sanitizer and then
calls EvalPlus's official evaluator. Local execution is the default for this
workspace; set ``ALLOW_UNSAFE_LOCAL_EXECUTION=0`` to require Bubblewrap.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import importlib.metadata as importlib_metadata
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from eval_common import add_vllm_arguments, append_jsonl, atomic_write_json, batched, read_json, read_jsonl_tolerant


OOD_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = OOD_ROOT / "EvalPlus" / "manifest.json"
EVALPLUS_COMMIT = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"
BENCHMARK_KEYS = ("humanevalplus", "mbppplus")

# These are the exact defaults in EvalPlus codegen.py at the pinned commit.
OFFICIAL_INSTRUCTION_PREFIX = (
    "Please provide a self-contained Python script that solves the following "
    "problem in a markdown code block:"
)
OFFICIAL_RESPONSE_PREFIX = (
    "Below is a Python script with a self-contained function that solves the "
    "problem and passes corresponding tests:"
)


def _load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    manifest = read_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported EvalPlus manifest: {path}")
    pinned = manifest.get("evalplus", {}).get("commit")
    if pinned != EVALPLUS_COMMIT:
        raise ValueError(
            f"EvalPlus manifest commit mismatch: expected {EVALPLUS_COMMIT}, got {pinned!r}"
        )
    datasets = manifest.get("datasets")
    if not isinstance(datasets, dict) or set(datasets) != set(BENCHMARK_KEYS):
        raise ValueError(
            f"EvalPlus manifest must define exactly {', '.join(BENCHMARK_KEYS)}"
        )
    return manifest


def benchmark_spec(benchmark: str) -> dict[str, Any]:
    if benchmark not in BENCHMARK_KEYS:
        raise ValueError(
            f"benchmark must be one of {', '.join(BENCHMARK_KEYS)}: {benchmark}"
        )
    spec = dict(_load_manifest()["datasets"][benchmark])
    spec["benchmark"] = benchmark
    return spec


def default_data_file(benchmark: str) -> Path:
    return OOD_ROOT / "EvalPlus" / benchmark_spec(benchmark)["path"]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset_file(benchmark: str, data_file: Path | str) -> dict[str, Any]:
    """Validate the exact pinned compressed artifact and its JSONL contents."""

    spec = benchmark_spec(benchmark)
    path = Path(data_file)
    if not path.is_file():
        raise FileNotFoundError(f"EvalPlus dataset does not exist: {path}")

    compressed_bytes = path.stat().st_size
    if compressed_bytes != spec["compressed_bytes"]:
        raise ValueError(
            f"{benchmark} compressed size mismatch: expected "
            f"{spec['compressed_bytes']}, got {compressed_bytes}: {path}"
        )
    digest = sha256_file(path)
    if digest != spec["sha256"]:
        raise ValueError(
            f"{benchmark} SHA-256 mismatch: expected {spec['sha256']}, "
            f"got {digest}: {path}"
        )

    required_fields = set(spec["required_fields"])
    task_ids: set[str] = set()
    count = 0
    uncompressed_bytes = 0
    try:
        with gzip.open(path, "rb") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                uncompressed_bytes += len(raw_line)
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"Invalid gzip JSONL at {path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected a JSON object at {path}:{line_number}")
                missing = required_fields.difference(row)
                if missing:
                    raise ValueError(
                        f"Missing fields at {path}:{line_number}: {sorted(missing)}"
                    )
                task_id = row.get("task_id")
                if not isinstance(task_id, str) or not task_id.startswith(
                    spec["task_id_prefix"]
                ):
                    raise ValueError(
                        f"Invalid task_id at {path}:{line_number}: {task_id!r}"
                    )
                if task_id in task_ids:
                    raise ValueError(f"Duplicate task_id in {path}: {task_id}")
                task_ids.add(task_id)
                for field in ("prompt", "canonical_solution", "entry_point"):
                    if not isinstance(row[field], str) or not row[field]:
                        raise ValueError(
                            f"{field} must be a non-empty string at {path}:{line_number}"
                        )
                for field in ("base_input", "plus_input"):
                    # The pinned MBPP+ release intentionally stores Mbpp/793's
                    # empty plus_input as {}, and the official loader preserves
                    # it. Keep this one release-specific schema exception exact.
                    mbpp_793_empty_plus = (
                        benchmark == "mbppplus"
                        and task_id == "Mbpp/793"
                        and field == "plus_input"
                        and row[field] == {}
                    )
                    if not isinstance(row[field], list) and not mbpp_793_empty_plus:
                        raise ValueError(
                            f"{field} must be a list at {path}:{line_number} "
                            "(except pinned Mbpp/793 plus_input={})"
                        )
                count += 1
    except (OSError, EOFError) as exc:
        raise ValueError(f"Invalid or truncated gzip file: {path}: {exc}") from exc

    if uncompressed_bytes != spec["uncompressed_bytes"]:
        raise ValueError(
            f"{benchmark} uncompressed size mismatch: expected "
            f"{spec['uncompressed_bytes']}, got {uncompressed_bytes}: {path}"
        )
    if count != spec["count"]:
        raise ValueError(
            f"{benchmark} task count mismatch: expected {spec['count']}, got {count}"
        )
    return {
        "benchmark": benchmark,
        "version": spec["version"],
        "path": str(path.resolve()),
        "compressed_bytes": compressed_bytes,
        "uncompressed_bytes": uncompressed_bytes,
        "sha256": digest,
        "count": count,
    }


def verify_evalplus_install() -> dict[str, str]:
    """Require an installation originating from the pinned VCS commit."""

    try:
        distribution = importlib_metadata.distribution("evalplus")
    except importlib_metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "EvalPlus is not installed. Run: python -m pip install -r "
            "evaluation/requirements-evalplus.txt"
        ) from exc

    raw_direct_url = distribution.read_text("direct_url.json")
    if not raw_direct_url:
        raise RuntimeError(
            "Cannot verify the EvalPlus source revision: direct_url.json is missing. "
            "Reinstall from evaluation/requirements-evalplus.txt."
        )
    try:
        direct_url = json.loads(raw_direct_url)
    except json.JSONDecodeError as exc:
        raise RuntimeError("EvalPlus direct_url.json is invalid") from exc
    commit = direct_url.get("vcs_info", {}).get("commit_id")
    if not isinstance(commit, str) or commit.lower() != EVALPLUS_COMMIT:
        raise RuntimeError(
            f"EvalPlus revision mismatch: expected {EVALPLUS_COMMIT}, got {commit!r}. "
            "Reinstall from evaluation/requirements-evalplus.txt."
        )

    humaneval_module = importlib.import_module("evalplus.data.humaneval")
    mbpp_module = importlib.import_module("evalplus.data.mbpp")
    if humaneval_module.HUMANEVAL_PLUS_VERSION != "v0.1.10":
        raise RuntimeError("Pinned EvalPlus has an unexpected HumanEval+ version")
    if mbpp_module.MBPP_PLUS_VERSION != "v0.2.0":
        raise RuntimeError("Pinned EvalPlus has an unexpected MBPP+ version")
    return {
        "commit": commit.lower(),
        "distribution_version": distribution.version,
    }


def _configure_dataset_override(benchmark: str, data_file: Path) -> None:
    spec = benchmark_spec(benchmark)
    resolved = str(data_file.resolve(strict=True))
    os.environ[spec["override_env"]] = resolved
    if benchmark == "humanevalplus":
        module = importlib.import_module("evalplus.data.humaneval")
        module.HUMANEVAL_OVERRIDE_PATH = resolved
    else:
        module = importlib.import_module("evalplus.data.mbpp")
        module.MBPP_OVERRIDE_PATH = resolved


def load_official_problems(benchmark: str, data_file: Path) -> dict[str, dict[str, Any]]:
    """Load through the pinned EvalPlus API after forcing a local override."""

    spec = benchmark_spec(benchmark)
    verify_evalplus_install()
    _configure_dataset_override(benchmark, data_file)
    data_module = importlib.import_module("evalplus.data")
    if benchmark == "humanevalplus":
        problems = data_module.get_human_eval_plus(version=spec["version"])
    else:
        problems = data_module.get_mbpp_plus(version=spec["version"])
    if len(problems) != spec["count"]:
        raise RuntimeError(
            f"EvalPlus API returned {len(problems)} {benchmark} tasks; "
            f"expected {spec['count']}"
        )
    return problems


class _ExplicitThinkingTokenizer:
    """Proxy that keeps EvalPlus's prompt builder but fixes Qwen thinking mode."""

    def __init__(self, tokenizer: Any, enable_thinking: bool):
        self._tokenizer = tokenizer
        self.chat_template = tokenizer.chat_template
        self._enable_thinking = enable_thinking

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> str:
        kwargs["enable_thinking"] = self._enable_thinking
        return self._tokenizer.apply_chat_template(*args, **kwargs)


def build_official_chat_prompt(
    task_prompt: str,
    tokenizer: Any,
    *,
    enable_thinking: bool,
    prompt_builder: Callable[..., str] | None = None,
) -> str:
    """Use EvalPlus's official chat prompt with an explicit thinking setting."""

    if tokenizer.chat_template is None:
        raise RuntimeError("EvalPlus chat evaluation requires a tokenizer chat_template")
    if prompt_builder is None:
        verify_evalplus_install()
        prompt_builder = importlib.import_module(
            "evalplus.provider.utility"
        ).make_raw_chat_prompt
    proxy = _ExplicitThinkingTokenizer(tokenizer, enable_thinking)
    return prompt_builder(
        task_prompt.strip() + "\n",
        OFFICIAL_INSTRUCTION_PREFIX,
        OFFICIAL_RESPONSE_PREFIX,
        proxy,
    )


class EvalPlusVLLMGenerator:
    """vLLM generation matching pinned EvalPlus chat/stop behavior."""

    def __init__(self, args: argparse.Namespace):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        verify_evalplus_install()
        utility = importlib.import_module("evalplus.provider.utility")
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model_path, trust_remote_code=True
        )
        self.prompt_builder = utility.make_raw_chat_prompt
        self.llm = LLM(
            model=args.model_path,
            max_model_len=args.max_model_len,
            trust_remote_code=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            enable_chunked_prefill=True,
            seed=args.seed,
            enforce_eager=args.enforce_eager,
        )
        self.sampling_params = SamplingParams(
            n=1,
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=args.seed,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            stop=list(utility.EOS) + ["\n```\n"],
        )
        self.last_generation_metadata: list[dict[str, Any]] = []

    def generate(self, requests: list[dict[str, Any]]) -> list[str]:
        prompts = [
            build_official_chat_prompt(
                item["prompt"],
                self.tokenizer,
                enable_thinking=self.args.enable_thinking,
                prompt_builder=self.prompt_builder,
            )
            for item in requests
        ]
        outputs = self.llm.generate(
            prompts, self.sampling_params, use_tqdm=True
        )
        responses: list[str] = []
        self.last_generation_metadata = []
        for output in outputs:
            candidate = output.outputs[0]
            responses.append(candidate.text.replace("\t", "    "))
            stop_reason = getattr(candidate, "stop_reason", None)
            if stop_reason is not None and not isinstance(
                stop_reason, (str, int, float, bool)
            ):
                stop_reason = str(stop_reason)
            self.last_generation_metadata.append(
                {
                    "finish_reason": getattr(candidate, "finish_reason", None),
                    "stop_reason": stop_reason,
                    "output_tokens": len(getattr(candidate, "token_ids", ()) or ()),
                }
            )
        return responses


def _atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _prediction_metadata_path(predictions: Path) -> Path:
    return Path(str(predictions) + ".run.json")


def _score_metadata_path(output: Path) -> Path:
    return Path(str(output) + ".run.json")


def _resolve_data_file(benchmark: str, value: Path | None) -> Path:
    return value if value is not None else default_data_file(benchmark)


def _inference_contract(
    args: argparse.Namespace,
    data_validation: dict[str, Any],
    selected_task_ids: list[str],
) -> dict[str, Any]:
    return {
        "benchmark": args.benchmark,
        "evalplus_commit": EVALPLUS_COMMIT,
        "dataset": {
            "version": data_validation["version"],
            "sha256": data_validation["sha256"],
            "count": data_validation["count"],
            "path": data_validation["path"],
        },
        "model_path": str(Path(args.model_path).resolve()),
        "prompt": {
            "mode": "official_chat",
            "instruction_prefix": OFFICIAL_INSTRUCTION_PREFIX,
            "response_prefix": OFFICIAL_RESPONSE_PREFIX,
            "enable_thinking": args.enable_thinking,
        },
        "sampling": {
            "strategy": "greedy",
            "n": 1,
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
            "seed": args.seed,
        },
        "engine": {
            "tensor_parallel_size": args.tensor_parallel_size,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": args.enforce_eager,
        },
        "selection": {
            "start_index": args.start_index,
            "max_samples": args.max_samples,
            "task_ids": selected_task_ids,
        },
    }


def _validate_prediction_rows(
    rows: list[dict[str, Any]], expected_task_ids: list[str], *, complete: bool
) -> dict[str, dict[str, Any]]:
    expected = set(expected_task_ids)
    indexed: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Prediction row {index} is not a JSON object")
        task_id = row.get("task_id")
        response = row.get("raw_response")
        if task_id not in expected:
            raise ValueError(f"Unexpected prediction task_id at row {index}: {task_id!r}")
        if task_id in indexed:
            raise ValueError(f"Duplicate prediction task_id: {task_id}")
        if not isinstance(response, str):
            raise ValueError(f"raw_response must be a string for task {task_id}")
        indexed[task_id] = row
    if complete and set(indexed) != expected:
        missing = [task_id for task_id in expected_task_ids if task_id not in indexed]
        raise ValueError(
            f"Predictions are incomplete: missing {len(missing)} task(s), "
            f"first missing={missing[:5]}"
        )
    return indexed


def run_inference(args: argparse.Namespace) -> None:
    if args.temperature != 0.0:
        raise ValueError("EvalPlus is fixed to greedy decoding: --temperature must be 0")
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if args.start_index < 0 or args.max_samples < -1:
        raise ValueError("--start-index must be non-negative and --max-samples must be -1 or non-negative")

    data_file = _resolve_data_file(args.benchmark, args.data_file)
    data_validation = validate_dataset_file(args.benchmark, data_file)
    problems = load_official_problems(args.benchmark, data_file)
    all_items = list(problems.items())
    stop = None if args.max_samples < 0 else args.start_index + args.max_samples
    selected = all_items[args.start_index:stop]
    if not selected:
        raise ValueError("The requested EvalPlus task selection is empty")
    selected_task_ids = [task_id for task_id, _ in selected]
    contract = _inference_contract(args, data_validation, selected_task_ids)

    output = args.output
    if output.suffix != ".jsonl":
        raise ValueError(f"EvalPlus prediction output must end in .jsonl: {output}")
    partial = Path(str(output) + ".partial.jsonl")
    metadata_path = _prediction_metadata_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        output.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
    elif output.exists() and not args.resume:
        raise FileExistsError(f"Output exists; use --resume or --overwrite: {output}")
    elif partial.exists() and not args.resume:
        raise FileExistsError(
            f"Partial output exists; use --resume or --overwrite: {partial}"
        )

    existing_state = output.exists() or partial.exists() or metadata_path.exists()
    if existing_state:
        if not args.resume:
            raise FileExistsError("Existing EvalPlus run state requires --resume or --overwrite")
        if not metadata_path.is_file():
            raise RuntimeError(
                f"Refusing to resume without inference metadata: {metadata_path}"
            )
        recorded = read_json(metadata_path)
        if recorded.get("contract") != contract:
            raise RuntimeError(
                "Refusing to resume EvalPlus inference with a changed run contract"
            )
    else:
        atomic_write_json(
            metadata_path,
            {"contract": contract, "created_unix_time": time.time()},
        )

    if output.exists():
        if partial.exists():
            raise RuntimeError(f"Both final and partial predictions exist: {output}, {partial}")
        rows = read_jsonl_tolerant(output)
        _validate_prediction_rows(rows, selected_task_ids, complete=True)
        metadata = read_json(metadata_path)
        if "completed_unix_time" not in metadata or "prediction_sha256" not in metadata:
            metadata["completed_unix_time"] = time.time()
            metadata["prediction_sha256"] = sha256_file(output)
            atomic_write_json(metadata_path, metadata)
        print(f"Inference already complete: {output}")
        return

    rows = read_jsonl_tolerant(partial)
    indexed = _validate_prediction_rows(rows, selected_task_ids, complete=False)
    if partial.exists():
        # Remove a possibly truncated final line before appending resumed rows.
        _atomic_write_jsonl(partial, rows)

    remaining = [(task_id, problem) for task_id, problem in selected if task_id not in indexed]
    if remaining:
        generator = EvalPlusVLLMGenerator(args)
        for task_batch in batched(remaining, args.batch_size):
            requests = [{"prompt": problem["prompt"]} for _, problem in task_batch]
            responses = generator.generate(requests)
            if len(responses) != len(task_batch):
                raise RuntimeError(
                    f"vLLM returned {len(responses)} outputs for {len(task_batch)} prompts"
                )
            generation_metadata = getattr(generator, "last_generation_metadata", [])
            batch_rows = []
            for index, ((task_id, problem), response) in enumerate(
                zip(task_batch, responses)
            ):
                item = {
                    "task_id": task_id,
                    "raw_response": response,
                    "prompt_sha256": hashlib.sha256(
                        problem["prompt"].encode("utf-8")
                    ).hexdigest(),
                }
                if index < len(generation_metadata):
                    item["generation"] = generation_metadata[index]
                batch_rows.append(item)
            append_jsonl(partial, batch_rows)

    final_rows = read_jsonl_tolerant(partial)
    _validate_prediction_rows(final_rows, selected_task_ids, complete=True)
    os.replace(partial, output)
    metadata = read_json(metadata_path)
    metadata["completed_unix_time"] = time.time()
    metadata["prediction_sha256"] = sha256_file(output)
    atomic_write_json(metadata_path, metadata)
    print(f"Wrote {len(final_rows)} raw EvalPlus predictions to {output}")


def require_scoring_sandbox() -> str:
    unsafe = os.environ.get("ALLOW_UNSAFE_LOCAL_EXECUTION", "1")
    if unsafe not in ("0", "1"):
        raise RuntimeError("ALLOW_UNSAFE_LOCAL_EXECUTION must be 0 or 1")
    if os.environ.get("EVALPLUS_SANDBOX_ACTIVE") == "1":
        return "bubblewrap"
    if unsafe == "1":
        print(
            "WARNING: executing model-generated code without Bubblewrap "
            "(default local scoring mode). Set ALLOW_UNSAFE_LOCAL_EXECUTION=0 "
            "to require Bubblewrap.",
            file=sys.stderr,
        )
        return "unsafe-local"
    raise RuntimeError(
        "ALLOW_UNSAFE_LOCAL_EXECUTION=0 requires EvalPlus scoring to run through "
        "the Bubblewrap path in evaluation/run_evalplus_sandbox.sh."
    )


def _validate_prediction_metadata(
    benchmark: str,
    predictions: Path,
    data_validation: dict[str, Any],
) -> dict[str, Any]:
    metadata_path = _prediction_metadata_path(predictions)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Prediction metadata is missing: {metadata_path}")
    metadata = read_json(metadata_path)
    contract = metadata.get("contract")
    if not isinstance(contract, dict):
        raise ValueError(f"Invalid prediction metadata contract: {metadata_path}")
    if contract.get("benchmark") != benchmark:
        raise ValueError(
            f"Prediction benchmark mismatch: {contract.get('benchmark')!r} != {benchmark!r}"
        )
    if contract.get("evalplus_commit") != EVALPLUS_COMMIT:
        raise ValueError("Prediction metadata uses a different EvalPlus commit")
    dataset = contract.get("dataset", {})
    if (
        dataset.get("version") != data_validation["version"]
        or dataset.get("sha256") != data_validation["sha256"]
        or dataset.get("count") != data_validation["count"]
    ):
        raise ValueError("Prediction metadata uses a different EvalPlus dataset")
    sampling = contract.get("sampling", {})
    if sampling.get("strategy") != "greedy" or sampling.get("n") != 1:
        raise ValueError("Predictions were not generated with required greedy n=1")
    if contract.get("prompt", {}).get("mode") != "official_chat":
        raise ValueError("Predictions did not use the official EvalPlus chat prompt")
    return metadata


def prepare_sanitized_samples(
    predictions: Path,
    sanitized_samples: Path,
    diagnostics_path: Path,
    problems: dict[str, dict[str, Any]],
    sanitizer: Callable[..., str],
) -> tuple[int, str, str]:
    expected_task_ids = list(problems)
    rows = read_jsonl_tolerant(predictions)
    indexed = _validate_prediction_rows(rows, expected_task_ids, complete=True)
    sanitized_rows = []
    diagnostics = []
    for task_id in expected_task_ids:
        raw_response = indexed[task_id]["raw_response"]
        diagnostic: dict[str, Any] = {
            "task_id": task_id,
            "raw_response_sha256": hashlib.sha256(
                raw_response.encode("utf-8")
            ).hexdigest(),
        }
        try:
            solution = sanitizer(
                code=raw_response,
                entrypoint=problems[task_id]["entry_point"],
            )
            if not isinstance(solution, str):
                diagnostic.update(
                    {
                        "status": "sanitize_error",
                        "error_type": "InvalidSanitizerReturn",
                        "error_message": (
                            "evalplus.sanitize.sanitize returned "
                            f"{type(solution).__name__}, expected str"
                        ),
                    }
                )
                solution = ""
            elif not solution.strip():
                diagnostic["status"] = "empty"
            else:
                diagnostic["status"] = "ok"
        except Exception as exc:
            # Preserve every task ID. An empty solution is syntactically safe
            # and deterministically fails the official entry-point lookup.
            solution = ""
            diagnostic.update(
                {
                    "status": "sanitize_error",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:1000],
                }
            )
        diagnostic["sanitized_chars"] = len(solution)
        diagnostics.append(diagnostic)
        sanitized_rows.append({"task_id": task_id, "solution": solution})
    _atomic_write_jsonl(sanitized_samples, sanitized_rows)
    atomic_write_json(
        diagnostics_path,
        {
            "sample_count": len(diagnostics),
            "status_counts": {
                status: sum(item["status"] == status for item in diagnostics)
                for status in ("ok", "empty", "sanitize_error")
            },
            "samples": diagnostics,
        },
    )
    return (
        len(sanitized_rows),
        sha256_file(sanitized_samples),
        sha256_file(diagnostics_path),
    )


def _validate_official_results(
    results: dict[str, Any], expected_task_ids: list[str]
) -> None:
    if not isinstance(results, dict) or not isinstance(results.get("eval"), dict):
        raise ValueError("Official EvalPlus output is missing the eval mapping")
    if set(results["eval"]) != set(expected_task_ids):
        raise ValueError(
            "Official EvalPlus output task IDs do not match the pinned dataset"
        )
    if not isinstance(results.get("pass_at_k"), dict):
        raise ValueError("Official EvalPlus output is missing pass_at_k")


def _metrics_from_official(
    benchmark: str, spec: dict[str, Any], results: dict[str, Any]
) -> dict[str, Any]:
    official = results["pass_at_k"]
    base = official.get("base", {})
    plus = official.get("plus", {})
    if "pass@1" not in base or "pass@1" not in plus:
        raise ValueError("Official EvalPlus output does not contain base/plus pass@1")
    return {
        "benchmark": benchmark,
        "dataset_version": spec["version"],
        "evalplus_commit": EVALPLUS_COMMIT,
        "sample_count": len(results["eval"]),
        "greedy_n": 1,
        "base": {"pass@1": base["pass@1"]},
        "plus": {"pass@1": plus["pass@1"]},
        "official_pass_at_k": official,
    }


def print_score_summary(benchmark: str, metrics: dict[str, Any]) -> None:
    print(
        f"Official {benchmark} score complete: "
        f"base pass@1={metrics['base']['pass@1']:.6f}, "
        f"plus pass@1={metrics['plus']['pass@1']:.6f}"
    )


def _load_scoring_runtime(
    benchmark: str, data_file: Path
) -> tuple[
    dict[str, dict[str, Any]],
    Callable[..., str],
    Callable[..., Any],
]:
    problems = load_official_problems(benchmark, data_file)
    sanitizer = importlib.import_module("evalplus.sanitize").sanitize
    evaluator = importlib.import_module("evalplus.evaluate").evaluate
    return problems, sanitizer, evaluator


def run_scoring(args: argparse.Namespace) -> None:
    sandbox_mode = require_scoring_sandbox()
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if args.parallel is not None and args.parallel <= 0:
        raise ValueError("--parallel must be positive")
    if not args.predictions.is_file():
        raise FileNotFoundError(f"Predictions do not exist: {args.predictions}")

    data_file = _resolve_data_file(args.benchmark, args.data_file)
    data_validation = validate_dataset_file(args.benchmark, data_file)
    prediction_metadata = _validate_prediction_metadata(
        args.benchmark, args.predictions, data_validation
    )
    spec = benchmark_spec(args.benchmark)
    problems, sanitizer, official_evaluate = _load_scoring_runtime(
        args.benchmark, data_file
    )
    expected_task_ids = list(problems)
    prediction_rows = read_jsonl_tolerant(args.predictions)
    _validate_prediction_rows(prediction_rows, expected_task_ids, complete=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    sanitized_samples = args.sanitized_samples or args.output.with_name(
        f"{args.benchmark}_samples.sanitized.jsonl"
    )
    sanitized_samples.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path = args.diagnostics or args.output.with_name(
        f"{args.benchmark}_extraction_diagnostics.json"
    )
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    score_metadata_path = _score_metadata_path(args.output)
    score_contract = {
        "benchmark": args.benchmark,
        "evalplus_commit": EVALPLUS_COMMIT,
        "dataset_version": spec["version"],
        "dataset_sha256": data_validation["sha256"],
        "prediction_sha256": sha256_file(args.predictions),
        "prediction_contract": prediction_metadata["contract"],
        "official_dataset": spec["official_dataset"],
        "sanitizer": "evalplus.sanitize.sanitize",
        "evaluator": "evalplus.evaluate.evaluate",
    }

    if args.overwrite:
        args.output.unlink(missing_ok=True)
        args.metrics.unlink(missing_ok=True)
        sanitized_samples.unlink(missing_ok=True)
        diagnostics_path.unlink(missing_ok=True)
        score_metadata_path.unlink(missing_ok=True)
    elif args.output.exists() and not args.resume:
        raise FileExistsError(
            f"Score output exists; use --resume or --overwrite: {args.output}"
        )

    if args.output.exists() and not score_metadata_path.exists():
        raise RuntimeError(
            f"Refusing to resume score output without metadata: {score_metadata_path}"
        )
    if score_metadata_path.exists():
        score_metadata = read_json(score_metadata_path)
        if score_metadata.get("contract") != score_contract:
            raise RuntimeError(
                "Refusing to resume EvalPlus scoring with a changed run contract"
            )

    sample_count, sanitized_sha256, diagnostics_sha256 = prepare_sanitized_samples(
        args.predictions,
        sanitized_samples,
        diagnostics_path,
        problems,
        sanitizer,
    )

    if args.output.exists():
        results = read_json(args.output)
        _validate_official_results(results, expected_task_ids)
        metrics = _metrics_from_official(args.benchmark, spec, results)
        atomic_write_json(args.metrics, metrics)
        atomic_write_json(
            score_metadata_path,
            {
                "contract": score_contract,
                "sandbox": sandbox_mode,
                "sample_count": sample_count,
                "sanitized_samples": sanitized_samples.name,
                "sanitized_sha256": sanitized_sha256,
                "extraction_diagnostics": diagnostics_path.name,
                "extraction_diagnostics_sha256": diagnostics_sha256,
                "completed_unix_time": time.time(),
                "result_sha256": sha256_file(args.output),
            },
        )
        print(f"Scoring already complete: {args.output}")
        print_score_summary(args.benchmark, metrics)
        return

    temporary_output: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=args.output.parent,
            prefix=f".{args.output.name}.",
            suffix=".json",
            delete=False,
        ) as handle:
            temporary_output = Path(handle.name)
        temporary_output.unlink()
        official_evaluate(
            dataset=spec["official_dataset"],
            samples=str(sanitized_samples),
            parallel=args.parallel,
            version=spec["version"],
            output_file=str(temporary_output),
        )
        if not temporary_output.is_file():
            raise RuntimeError("Official EvalPlus evaluator did not create its output")
        results = read_json(temporary_output)
        _validate_official_results(results, expected_task_ids)
        os.replace(temporary_output, args.output)
        temporary_output = None
    finally:
        if temporary_output is not None:
            temporary_output.unlink(missing_ok=True)

    metrics = _metrics_from_official(args.benchmark, spec, results)
    atomic_write_json(args.metrics, metrics)
    atomic_write_json(
        score_metadata_path,
        {
            "contract": score_contract,
            "sandbox": sandbox_mode,
            "sample_count": sample_count,
            "sanitized_samples": sanitized_samples.name,
            "sanitized_sha256": sanitized_sha256,
            "extraction_diagnostics": diagnostics_path.name,
            "extraction_diagnostics_sha256": diagnostics_sha256,
            "completed_unix_time": time.time(),
            "result_sha256": sha256_file(args.output),
        },
    )
    print_score_summary(args.benchmark, metrics)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate one raw response per task")
    infer.add_argument("--benchmark", required=True, choices=BENCHMARK_KEYS)
    infer.add_argument("--data-file", type=Path)
    add_vllm_arguments(infer)
    infer.set_defaults(
        func=run_inference,
        batch_size=16,
        max_model_len=4096,
        max_tokens=768,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        enable_thinking=False,
        disable_thinking=True,
    )

    score = subparsers.add_parser(
        "score", help="Sanitize and score with the official EvalPlus API"
    )
    score.add_argument("--benchmark", required=True, choices=BENCHMARK_KEYS)
    score.add_argument("--data-file", type=Path)
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--sanitized-samples", type=Path)
    score.add_argument("--diagnostics", type=Path)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--parallel", type=int)
    score.add_argument("--resume", action="store_true")
    score.add_argument("--overwrite", action="store_true")
    score.set_defaults(func=run_scoring)

    validate = subparsers.add_parser(
        "validate-data", help="Validate a pinned release dataset without EvalPlus installed"
    )
    validate.add_argument("--benchmark", required=True, choices=BENCHMARK_KEYS)
    validate.add_argument("--data-file", type=Path, required=True)
    validate.set_defaults(func=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "validate-data":
        print(json.dumps(validate_dataset_file(args.benchmark, args.data_file), indent=2))
        return
    args.func(args)


if __name__ == "__main__":
    main()
