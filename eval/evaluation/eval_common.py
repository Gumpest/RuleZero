"""Shared, lightweight utilities for local OOD benchmark evaluation."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Iterator


def read_json(path: Path | str) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path | str, value: Any) -> None:
    path = Path(path)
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


def append_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl_tolerant(path: Path | str) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise
    return rows


def batched(items: list[Any], batch_size: int) -> Iterator[list[Any]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def image_data_url(path: Path | str) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image does not exist: {path}")
    raw = path.read_bytes()
    # Some public benchmark files keep a .png filename while storing JPEG
    # bytes. Prefer the content signature so strict multimodal backends receive
    # a correct data-URL media type.
    if raw.startswith(b"\xff\xd8\xff"):
        media_type = "image/jpeg"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        media_type = "image/png"
    elif raw.startswith((b"GIF87a", b"GIF89a")):
        media_type = "image/gif"
    elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        media_type = "image/webp"
    else:
        media_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def add_vllm_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-path", required=True, help="Local Hugging Face model/checkpoint path")
    parser.add_argument("--output", type=Path, required=True, help="Official-compatible prediction JSON")
    parser.add_argument("--resume", action="store_true", help="Resume from final JSON and .partial.jsonl")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output instead of resuming")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Pass enable_thinking=true to the model chat template",
    )
    thinking.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass enable_thinking=false to the model chat template",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-pixels", type=int, default=64 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    parser.add_argument(
        "--max-images-per-prompt",
        type=int,
        default=1,
        help="Maximum images accepted in one request",
    )
    parser.add_argument("--enforce-eager", action="store_true")


def validate_output_policy(output: Path, resume: bool, overwrite: bool) -> Path:
    if resume and overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    partial = Path(str(output) + ".partial.jsonl")
    if overwrite:
        output.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    elif output.exists() and not resume:
        raise FileExistsError(f"Output already exists; use --resume or --overwrite: {output}")
    return partial


class VLLMChatGenerator:
    """Thin vLLM chat wrapper with optional interleaved images."""

    def __init__(self, args: argparse.Namespace):
        from vllm import LLM, SamplingParams

        self.args = args
        llm_kwargs: dict[str, Any] = {
            "model": args.model_path,
            "max_model_len": args.max_model_len,
            "trust_remote_code": True,
            "limit_mm_per_prompt": {"image": args.max_images_per_prompt},
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "tensor_parallel_size": args.tensor_parallel_size,
            "enable_chunked_prefill": True,
            "seed": args.seed,
            "enforce_eager": args.enforce_eager,
            "mm_processor_kwargs": {
                "min_pixels": args.min_pixels,
                "max_pixels": args.max_pixels,
            },
        }
        self.llm = LLM(**llm_kwargs)
        sampling_kwargs: dict[str, Any] = {
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
        }
        if args.temperature > 0:
            sampling_kwargs["top_p"] = args.top_p
            sampling_kwargs["top_k"] = args.top_k
            sampling_kwargs["min_p"] = args.min_p
        self.sampling_params = SamplingParams(**sampling_kwargs)

    @staticmethod
    def _message(
        prompt: str,
        image_path: Path | None,
        content: list[dict[str, Any]] | None = None,
        system: str | None = None,
    ) -> list[dict[str, Any]]:
        if content is not None:
            converted: list[dict[str, Any]] = []
            for item in content:
                if item.get("type") == "image_path":
                    converted.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": image_data_url(item["path"])},
                        }
                    )
                elif item.get("type") == "image_url":
                    url = item.get("url")
                    if not isinstance(url, str) or not url:
                        raise ValueError(f"Invalid image URL content item: {item}")
                    converted.append(
                        {"type": "image_url", "image_url": {"url": url}}
                    )
                elif item.get("type") == "text":
                    converted.append({"type": "text", "text": str(item["text"])})
                else:
                    raise ValueError(f"Unsupported message content item: {item}")
            message_content: str | list[dict[str, Any]] = converted
        elif image_path is None:
            message_content = prompt
        else:
            message_content = [
                {"type": "image_url", "image_url": {"url": image_data_url(image_path)}},
                {"type": "text", "text": prompt},
            ]
        messages: list[dict[str, Any]] = []
        if system is not None and system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": message_content})
        return messages

    def generate(self, requests: list[dict[str, Any]]) -> list[str]:
        messages = [
            self._message(
                item.get("prompt", ""),
                item.get("image_path"),
                item.get("content"),
                item.get("system"),
            )
            for item in requests
        ]
        chat_template_kwargs = None
        if self.args.enable_thinking or self.args.disable_thinking:
            chat_template_kwargs = {"enable_thinking": self.args.enable_thinking}
        outputs = self.llm.chat(
            messages,
            sampling_params=self.sampling_params,
            use_tqdm=True,
            chat_template_kwargs=chat_template_kwargs,
        )
        self.last_generation_metadata = []
        responses: list[str] = []
        for output in outputs:
            candidate = output.outputs[0]
            responses.append(candidate.text)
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


def inference_run_metadata(args: argparse.Namespace, benchmark: str, protocol: dict[str, Any]) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "model_path": str(Path(args.model_path).resolve()),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p if args.temperature > 0 else None,
            "top_k": args.top_k if args.temperature > 0 else None,
            "min_p": args.min_p if args.temperature > 0 else None,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
            "enable_thinking": (
                args.enable_thinking
                if args.enable_thinking or args.disable_thinking
                else None
            ),
            "max_tokens": args.max_tokens,
            "seed": args.seed,
        },
        "engine": {
            "tensor_parallel_size": args.tensor_parallel_size,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "min_pixels": args.min_pixels,
            "max_pixels": args.max_pixels,
            "max_images_per_prompt": getattr(args, "max_images_per_prompt", 1),
        },
        "protocol": protocol,
        "created_unix_time": time.time(),
    }


def prediction_run_metadata(predictions: Path | str) -> dict[str, Any] | None:
    metadata_path = Path(str(predictions) + ".run.json")
    if not metadata_path.exists():
        return None
    metadata = read_json(metadata_path)
    if not isinstance(metadata, dict):
        raise ValueError(f"Prediction run metadata must be a JSON object: {metadata_path}")
    return metadata


def add_judge_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge-backend", choices=("openai", "azure"), default=os.getenv("JUDGE_BACKEND", "openai"))
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL"))
    parser.add_argument("--judge-api-key", default=os.getenv("JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY"))
    parser.add_argument(
        "--judge-base-url",
        default=os.getenv("JUDGE_BASE_URL") or os.getenv("OPENAI_BASE_URL"),
    )
    parser.add_argument("--judge-azure-endpoint", default=os.getenv("JUDGE_AZURE_ENDPOINT"))
    parser.add_argument("--judge-api-version", default=os.getenv("JUDGE_API_VERSION", "2024-02-01"))
    parser.add_argument("--judge-max-tokens", type=int, default=512)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-retries", type=int, default=5)
    parser.add_argument("--judge-disable-proxy", action="store_true")
    parser.add_argument("--judge-logid-header", action="store_true")


class JudgeClient:
    def __init__(self, args: argparse.Namespace):
        from openai import AzureOpenAI, OpenAI

        self.args = args
        if not args.judge_model:
            raise ValueError("--judge-model or JUDGE_MODEL is required in official judge mode")
        if not args.judge_api_key:
            raise ValueError("--judge-api-key or JUDGE_API_KEY is required in official judge mode")
        if args.judge_backend == "azure":
            if not args.judge_azure_endpoint:
                raise ValueError("--judge-azure-endpoint is required for the Azure backend")
            azure_kwargs: dict[str, Any] = {
                "api_key": args.judge_api_key,
                "azure_endpoint": args.judge_azure_endpoint,
                "api_version": args.judge_api_version,
                "timeout": 1800,
            }
            if getattr(args, "judge_logid_header", False):
                azure_kwargs["default_headers"] = {"X-TT-LOGID": uuid.uuid4().hex}
            if getattr(args, "judge_disable_proxy", False):
                import httpx

                azure_kwargs["http_client"] = httpx.Client(proxy=None, trust_env=False)
            self.client = AzureOpenAI(**azure_kwargs)
        else:
            kwargs: dict[str, Any] = {"api_key": args.judge_api_key, "timeout": 1800}
            if args.judge_base_url:
                kwargs["base_url"] = args.judge_base_url
            self.client = OpenAI(**kwargs)
        self.model = args.judge_model
        self.max_tokens = args.judge_max_tokens
        self.retries = args.judge_retries

    def complete(self, prompt: str, temperature: float | None = None) -> str:
        error: Exception | None = None
        for attempt in range(self.retries):
            try:
                request: dict[str, Any] = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                }
                request_temperature = (
                    getattr(self.args, "judge_temperature", 0.0)
                    if temperature is None
                    else temperature
                )
                if request_temperature is not None:
                    request["temperature"] = request_temperature
                if self.max_tokens > 0:
                    request["max_tokens"] = self.max_tokens
                response = self.client.chat.completions.create(**request)
                text = response.choices[0].message.content
                if text is not None and text.strip():
                    return text.strip()
                raise RuntimeError("Judge returned an empty response")
            except Exception as exc:  # external API errors vary by backend
                error = exc
                if attempt + 1 < self.retries:
                    time.sleep(min(30, 2**attempt))
        raise RuntimeError(f"Judge failed after {self.retries} attempts: {error}")


def judge_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "backend": args.judge_backend,
        "model": args.judge_model,
        "temperature": getattr(args, "judge_temperature", 0.0),
        "max_tokens": args.judge_max_tokens if args.judge_max_tokens > 0 else None,
        "retries": args.judge_retries,
        "base_url": args.judge_base_url,
        "azure_endpoint": args.judge_azure_endpoint,
        "api_version": args.judge_api_version if args.judge_backend == "azure" else None,
        "proxy_disabled": getattr(args, "judge_disable_proxy", False),
        "logid_header": getattr(args, "judge_logid_header", False),
    }
