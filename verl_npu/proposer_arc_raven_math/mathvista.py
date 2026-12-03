"""MathVista testmini conversion and deterministic local validation scoring.

This module does not import the standalone OOD evaluator at runtime.
It mirrors that evaluator's local extraction and normalization protocol so the
fixed validation reward remains synchronous, offline, and reproducible inside
verl.  The resulting number is not leaderboard-equivalent to MathVista's
official LLM-judge extraction score.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


MATHVISTA_BENCHMARK = "mathvista_testmini_local"
MATHVISTA_DATA_SOURCE = "mathvista_testmini_local"
MATHVISTA_SPLIT = "testmini"
MATHVISTA_DATA_REVISION = "2b6ad69445fbb5695c9b165475e8decdbeb97747"
MATHVISTA_EVALUATOR_REVISION = "c5acd37d75a8c8f9756cb66c78fe2e54fa2c31fb"
MATHVISTA_SCORING_PROTOCOL = "mathvista_local_deterministic_v1"
SOLUTION_CLIP_CHARS = 16_000

RAW_COLUMNS = {
    "pid",
    "decoded_image",
    "choices",
    "precision",
    "answer",
    "question_type",
    "answer_type",
    "metadata",
    "query",
}


def _metadata_value(metadata: dict[str, Any] | None, key: str) -> str:
    value = (metadata or {}).get(key)
    return "" if value is None else str(value)


def _validate_problem(problem: dict[str, Any], seen: set[str]) -> str:
    pid = str(problem.get("pid", "")).strip()
    if not pid:
        raise ValueError("MathVista row has an empty pid")
    if pid in seen:
        raise ValueError(f"duplicate MathVista pid: {pid}")
    seen.add(pid)

    query = problem.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"MathVista pid {pid} has an empty query")
    decoded = problem.get("decoded_image")
    image_bytes = decoded.get("bytes") if isinstance(decoded, dict) else None
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError(f"MathVista pid {pid} has no decoded image bytes")

    question_type = problem.get("question_type")
    answer_type = problem.get("answer_type")
    if question_type not in {"free_form", "multi_choice"}:
        raise ValueError(f"MathVista pid {pid} has unsupported question_type: {question_type}")
    if answer_type not in {"integer", "float", "list", "text"}:
        raise ValueError(f"MathVista pid {pid} has unsupported answer_type: {answer_type}")
    answer = problem.get("answer")
    if answer is None or str(answer) == "":
        raise ValueError(f"MathVista pid {pid} has no public answer")
    choices = problem.get("choices") or []
    if question_type == "multi_choice" and not choices:
        raise ValueError(f"MathVista pid {pid} is multi-choice but has no choices")
    if answer_type == "float":
        precision = problem.get("precision")
        if precision is None or int(precision) != precision or int(precision) < 0:
            raise ValueError(f"MathVista pid {pid} has invalid float precision: {precision}")
    return pid


def validate_source(path: Path, expected_rows: int | None = None) -> int:
    """Validate the labeled raw MathVista shard without writing any files."""
    import pyarrow.parquet as pq

    path = Path(path)
    schema = pq.read_schema(path)
    missing = RAW_COLUMNS - set(schema.names)
    if missing:
        raise ValueError(f"{path}: missing MathVista columns {sorted(missing)}")
    table = pq.read_table(path, columns=sorted(RAW_COLUMNS))
    if expected_rows is not None and table.num_rows != expected_rows:
        raise ValueError(f"expected {expected_rows} MathVista rows, got {table.num_rows}")
    seen: set[str] = set()
    for problem in table.to_pylist():
        _validate_problem(problem, seen)
    return table.num_rows


def verl_schema():
    """Return the fixed multimodal RL schema used by MathVista validation."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("data_source", pa.string()),
            pa.field(
                "prompt",
                pa.list_(pa.struct([pa.field("role", pa.string()), pa.field("content", pa.string())])),
            ),
            pa.field("images", pa.list_(pa.struct([pa.field("bytes", pa.binary())]))),
            pa.field("ability", pa.string()),
            pa.field(
                "reward_model",
                pa.struct([pa.field("style", pa.string()), pa.field("ground_truth", pa.string())]),
            ),
            pa.field(
                "extra_info",
                pa.struct(
                    [
                        pa.field("index", pa.int64()),
                        pa.field("split", pa.string()),
                        pa.field("task_id", pa.string()),
                        pa.field("pid", pa.string()),
                        pa.field("source", pa.string()),
                        pa.field("category", pa.string()),
                        pa.field("task", pa.string()),
                        pa.field("question_type", pa.string()),
                        pa.field("answer_type", pa.string()),
                        pa.field("scoring_protocol", pa.string()),
                    ]
                ),
            ),
        ]
    )


def build_validation_table(path: Path):
    """Convert a labeled raw MathVista testmini shard to verl's RL schema."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    source = pq.read_table(path, columns=sorted(RAW_COLUMNS))
    rows = []
    seen: set[str] = set()
    for index, problem in enumerate(source.to_pylist()):
        pid = _validate_problem(problem, seen)
        choices = [str(choice) for choice in (problem.get("choices") or [])]
        precision = problem.get("precision")
        if precision is not None:
            precision = int(precision)
        ground_truth = json.dumps(
            {
                "pid": pid,
                "answer": str(problem["answer"]),
                "choices": choices,
                "question_type": problem["question_type"],
                "answer_type": problem["answer_type"],
                "precision": precision,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        metadata = problem.get("metadata") or {}
        rows.append(
            {
                "data_source": MATHVISTA_DATA_SOURCE,
                "prompt": [{"role": "user", "content": f"<image>\n{problem['query']}"}],
                "images": [{"bytes": problem["decoded_image"]["bytes"]}],
                "ability": "mathvista",
                "reward_model": {"style": "rule", "ground_truth": ground_truth},
                "extra_info": {
                    "index": index,
                    "split": MATHVISTA_SPLIT,
                    "task_id": f"mathvista/{pid}",
                    "pid": pid,
                    "source": _metadata_value(metadata, "source"),
                    "category": _metadata_value(metadata, "category"),
                    "task": _metadata_value(metadata, "task"),
                    "question_type": problem["question_type"],
                    "answer_type": problem["answer_type"],
                    "scoring_protocol": MATHVISTA_SCORING_PROTOCOL,
                },
            }
        )
    return pa.Table.from_pylist(rows, schema=verl_schema())


def local_extract(response: str, problem: dict[str, Any]) -> str:
    """Deterministic answer extraction mirrored from the OOD evaluator."""
    response = str(response).strip()
    if not response:
        return ""
    # Validation answers are expected at the end.  Bound regex and edit-distance
    # work for pathological 49k-token rollouts while preserving normal outputs.
    if len(response) > SOLUTION_CLIP_CHARS:
        response = response[-SOLUTION_CLIP_CHARS:]
    boxed = re.findall(r"\\boxed\s*\{([^{}]+)\}", response)
    if boxed:
        return boxed[-1].strip()
    final = re.findall(r"(?im)(?:final answer|answer)\s*(?:is|:)?\s*([^\n]+)", response)
    if final:
        candidate = final[-1].strip().strip(".$")
    else:
        candidate = response.splitlines()[-1].strip().strip(".$")

    if problem["question_type"] == "multi_choice":
        letters = re.findall(r"(?<![A-Za-z])\(?([A-Z])\)?(?![A-Za-z])", candidate.upper())
        if letters:
            return letters[-1]
    if problem["answer_type"] in {"integer", "float"}:
        numbers = re.findall(r"[-+]?(?:\d+(?:,\d{3})*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", candidate)
        if numbers:
            return numbers[-1].replace(",", "")
    if problem["answer_type"] == "list":
        lists = re.findall(r"\[[^\[\]]*\]", response)
        if lists:
            return lists[-1]
    return candidate


def extract_answer(response: str, problem: dict[str, Any]) -> str:
    """Apply the evaluator's deterministic shortcuts before local extraction."""
    response = str(response)
    if not response:
        return ""
    choices = problem.get("choices") or []
    if problem["question_type"] == "multi_choice" and response in choices:
        return response
    if problem["answer_type"] == "integer":
        try:
            return str(int(response))
        except (TypeError, ValueError):
            pass
    if problem["answer_type"] == "float":
        try:
            return str(float(response))
        except (TypeError, ValueError):
            pass
    return local_extract(response, problem)


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for index, left_char in enumerate(left, 1):
        current = [index]
        for offset, right_char in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[offset] + 1,
                    previous[offset - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def normalize_extracted_answer(
    extraction: Any,
    choices: list[str] | None,
    question_type: str,
    answer_type: str,
    precision: float | int | None,
) -> str | None:
    """Match the local OOD evaluator's MathVista normalization semantics."""
    if question_type == "multi_choice":
        try:
            extraction = str(extraction).strip()
        except Exception:
            extraction = ""
        choices = choices or []
        if not choices:
            return None
        letters = re.findall(r"\(([a-zA-Z])\)", extraction)
        if letters:
            extraction = letters[0].upper()
        option_letters = [chr(ord("A") + index) for index in range(len(choices))]
        if extraction in option_letters:
            return choices[option_letters.index(extraction)]
        return min(choices, key=lambda choice: levenshtein(extraction, choice))
    if answer_type == "integer":
        try:
            return str(int(float(extraction)))
        except (TypeError, ValueError):
            return None
    if answer_type == "float":
        try:
            return str(round(float(extraction), int(precision)))
        except (TypeError, ValueError):
            return None
    if answer_type == "list":
        try:
            return str(extraction)
        except Exception:
            return None
    return None


def reward_score(solution_str: str, ground_truth: str) -> dict[str, Any]:
    """Return exact local MathVista accuracy in verl reward-manager format."""
    try:
        problem = json.loads(ground_truth)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid MathVista ground truth JSON") from exc
    required = {"pid", "answer", "choices", "question_type", "answer_type", "precision"}
    if not isinstance(problem, dict) or required - set(problem):
        raise ValueError("invalid MathVista ground truth fields")
    extraction = extract_answer(solution_str, problem)
    prediction = normalize_extracted_answer(
        extraction,
        problem["choices"],
        problem["question_type"],
        problem["answer_type"],
        problem["precision"],
    )
    correct = prediction == str(problem["answer"])
    value = float(correct)
    return {
        "score": value,
        "accuracy_reward": value,
        "extraction_valid": float(prediction is not None),
        "pred": "" if prediction is None else prediction,
        "extraction": extraction,
    }
