#!/usr/bin/env python3
"""Local-vLLM inference and official-aligned HallusionBench scoring.

The default deterministic scorer follows the pinned VLMEvalKit yes/no
extraction and reports its aAcc/fAcc/qAcc plus their official arithmetic mean
HB-Avg.
It also reports the original
HallusionBench paper metrics, whose figure accuracy excludes text-only VS
controls.  An optional legacy GPT-judge mode ports the original semantic
correct/incorrect/unclear prompt for verbose or ambiguous responses.  The
``vlmeval_aux_judge`` mode mirrors current VLMEvalKit by calling a text judge
only when exact Yes/No extraction returns Unknown.  The explicitly non-official
``relaxed_union_judge`` mode additionally runs the reference-aware semantic
judge on strict-incorrect responses and accepts an answer when either strict
extraction or the semantic judge marks it correct.  Strict-correct responses
short-circuit the union and do not spend an unnecessary semantic judge call.

Official reference: https://github.com/tianyi-lab/HallusionBench
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as futures
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from eval_common import (
    JudgeClient,
    VLLMChatGenerator,
    add_judge_arguments,
    add_vllm_arguments,
    append_jsonl,
    atomic_write_json,
    batched,
    inference_run_metadata,
    judge_metadata,
    prediction_run_metadata,
    read_json,
    read_jsonl_tolerant,
    validate_output_policy,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = SCRIPT_DIR.parent / "HallusionBench"
DEFAULT_DATA_FILE = DEFAULT_DATA_ROOT / "HallusionBench.tsv"
OFFICIAL_REPOSITORY_REVISION = "744007c232c292942c7f80eb61edb2465482da31"
VLMEVALKIT_REVISION = "2bb8a90b89088146cd9bf20ac454ad34077399c1"
DATA_URL = "https://opencompass.openxlab.space/utils/VLMEval/HallusionBench.tsv"
DATA_MD5 = "0c23ac0dc9ef46832d7a24504f2a0c7c"
DATA_SHA256 = "8f92be804abf146f24bfa1a98d8fcb1cba335f6b0dc69fc27ea698fa446df3b8"
OFFICIAL_JSON_SHA256 = (
    "ca6e0fb677dd56e5fb0e2700d06c58d01f8a6ae66e0f1773b2ac48c0a095d051"
)
IMAGE_SHA256SUMS_SHA256 = (
    "13c7a061cc92495119fc7166b894540ba096f34ffaef77da5815cb6d0f08d27b"
)
EXPECTED_COUNT = 1129
EXPECTED_UNIQUE_IMAGES = 346
YES_NO_SUFFIX = " Please answer yes or no."


def resolve_data_file(data_root: Path, data_file: Path | None = None) -> Path:
    path = data_file.resolve() if data_file else data_root.resolve() / "HallusionBench.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"HallusionBench TSV does not exist: {path}")
    return path


def _parse_index(row: dict[str, str]) -> tuple[str, str, str, str]:
    prefix = f"{row['l2-category']}_"
    index = row["index"]
    if not index.startswith(prefix):
        raise ValueError(
            f"HallusionBench index does not match l2-category: {index!r}"
        )
    components = index[len(prefix) :].split("_")
    if len(components) != 4:
        raise ValueError(f"Cannot parse HallusionBench index: {index!r}")
    return tuple(components)  # type: ignore[return-value]


def load_examples(
    data_root: Path = DEFAULT_DATA_ROOT, data_file: Path | None = None
) -> list[dict[str, Any]]:
    path = resolve_data_file(data_root, data_file)
    csv.field_size_limit(256 * 1024 * 1024)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {
            "category",
            "question",
            "gt_answer_details",
            "l2-category",
            "image_path",
            "index",
            "answer",
            "image",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"HallusionBench TSV is missing columns: {sorted(missing)}")
        rows = [dict(row) for row in reader]

    seen: set[str] = set()
    for row in rows:
        sample_id = str(row["index"])
        if sample_id in seen:
            raise ValueError(f"Duplicate HallusionBench index: {sample_id}")
        seen.add(sample_id)
        if row["category"] not in {"VD", "VS"}:
            raise ValueError(f"Invalid category for index={sample_id}: {row['category']!r}")
        if row["answer"] not in {"Yes", "No"}:
            raise ValueError(f"Invalid answer for index={sample_id}: {row['answer']!r}")
        visual_input, set_id, figure_id, question_id = _parse_index(row)
        if visual_input not in {"0", "1", "2"}:
            raise ValueError(f"Invalid visual_input for index={sample_id}: {visual_input}")
        row.update(
            {
                "visual_input": visual_input,
                "set_id": set_id,
                "figure_id": figure_id,
                "question_id": question_id,
                "subcategory": row["l2-category"].split("_", 1)[-1],
                "l2_category": row["l2-category"],
            }
        )
        has_image = bool(row["image"].strip())
        if has_image != bool(row["image_path"].strip()):
            raise ValueError(f"Image payload/path mismatch for index={sample_id}")
        if (visual_input == "0") != (not has_image):
            raise ValueError(f"visual_input/image mismatch for index={sample_id}")
    if not rows:
        raise ValueError(f"HallusionBench TSV is empty: {path}")
    return rows


def resolve_image(data_root: Path, example: dict[str, Any]) -> Path | None:
    relative = str(example.get("image_path", "")).strip()
    if not relative:
        return None
    path = data_root.resolve() / "images" / relative
    if not path.is_file():
        raise FileNotFoundError(
            f"Image for HallusionBench index={example['index']} does not exist: {path}"
        )
    return path


def build_prompt(example: dict[str, Any], prompt_style: str = "vlmeval_yes_no") -> str:
    question = str(example["question"]).strip()
    if prompt_style == "raw":
        return question
    if prompt_style == "vlmeval_yes_no":
        return question + YES_NO_SUFFIX
    raise ValueError(f"Unsupported HallusionBench prompt style: {prompt_style}")


def _select_examples(
    examples: list[dict[str, Any]], start: int, maximum: int
) -> list[dict[str, Any]]:
    if start < 0:
        raise ValueError("--start-index must be non-negative")
    selected = examples[start:]
    if maximum > 0:
        selected = selected[:maximum]
    return selected


def _prediction_row(example: dict[str, Any], prediction: str) -> dict[str, Any]:
    return {"index": example["index"], "prediction": prediction}


def run_inference(args: argparse.Namespace) -> None:
    data_root = args.data_root.resolve()
    data_file = resolve_data_file(data_root, args.data_file)
    prompt_style = getattr(args, "prompt_style", "vlmeval_yes_no")
    include_text_only = getattr(args, "include_text_only", False)
    eligible = load_examples(data_root, data_file)
    if not include_text_only:
        eligible = [example for example in eligible if example["visual_input"] != "0"]
    examples = _select_examples(
        eligible, args.start_index, args.max_samples
    )
    partial = validate_output_policy(args.output, args.resume, args.overwrite)
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        final = read_json(args.output)
        if not isinstance(final, list):
            raise ValueError("HallusionBench prediction JSON must be an array")
        completed.update({str(row["index"]): row for row in final})
    if args.resume:
        for row in read_jsonl_tolerant(partial):
            completed[str(row["index"])] = row

    valid = {example["index"] for example in examples}
    foreign = set(completed) - valid
    if foreign:
        raise ValueError(
            f"Resume file contains indices outside this run: {sorted(foreign)[:5]}"
        )
    pending = [example for example in examples if example["index"] not in completed]
    print(
        f"HallusionBench: total={len(examples)} completed={len(completed)} "
        f"pending={len(pending)}"
    )
    if pending:
        generator = VLLMChatGenerator(args)
        for batch in batched(pending, args.batch_size):
            requests = [
                {
                    "prompt": build_prompt(example, prompt_style),
                    "image_path": resolve_image(data_root, example),
                }
                for example in batch
            ]
            responses = generator.generate(requests)
            rows = [
                _prediction_row(example, response)
                for example, response in zip(batch, responses, strict=True)
            ]
            completed.update({str(row["index"]): row for row in rows})
            append_jsonl(partial, rows)

    ordered = [completed[example["index"]] for example in examples]
    atomic_write_json(args.output, ordered)
    partial.unlink(missing_ok=True)
    metadata = inference_run_metadata(
        args,
        benchmark="HallusionBench",
        protocol={
            "split": (
                "complete released benchmark"
                if include_text_only
                else "VLMEvalKit-default visual-only benchmark"
            ),
            "include_text_only": include_text_only,
            "dataset_selection": "full-1129" if include_text_only else "visual-only-951",
            "prompt_style": prompt_style,
            "prompt": (
                "raw released question"
                if prompt_style == "raw"
                else "question followed by VLMEvalKit yes/no suffix"
            ),
            "selected_count": len(examples),
            "start_index": args.start_index,
            "data_file": str(data_file),
            "data_md5": md5_file(data_file),
            "data_sha256": sha256_file(data_file),
            "official_repository_revision": OFFICIAL_REPOSITORY_REVISION,
            "vlmevalkit_revision": VLMEVALKIT_REVISION,
        },
    )
    atomic_write_json(Path(str(args.output) + ".run.json"), metadata)
    print(f"Saved {len(ordered)} predictions to {args.output}")


def process_punctuation(text: str) -> str:
    """Byte-for-byte logic equivalent to VLMEvalKit's helper."""
    output = text
    punctuation = [
        ";",
        "/",
        "[",
        "]",
        '"',
        "{",
        "}",
        "(",
        ")",
        "=",
        "+",
        "\\",
        "_",
        "-",
        ">",
        "<",
        "@",
        "`",
        ",",
        "?",
        "!",
    ]
    comma_strip = re.compile(r"(\d)(,)(\d)")
    period_strip = re.compile(r"(?<!\d)\.(?!\d)")
    for item in punctuation:
        if item + " " in text or " " + item in text or comma_strip.search(text):
            output = output.replace(item, "")
        else:
            output = output.replace(item, " ")
    return period_strip.sub("", output)


def extract_yes_no(prediction: Any) -> str:
    text = str(prediction)
    think_end = text.lower().rfind("</think>")
    if think_end >= 0:
        text = text[think_end + len("</think>") :]
        # Thinking models commonly wrap the final answer in Markdown, e.g.
        # ``**Yes**``.  Strip formatting only from the post-thinking answer;
        # non-thinking extraction remains byte-for-byte VLMEvalKit-compatible.
        text = re.sub(r"[*_#]+", " ", text)
    words = process_punctuation(text.lower()).split()
    if "yes" in words and "no" not in words:
        return "Yes"
    if "yes" not in words and "no" in words:
        return "No"
    return "Unknown"


def build_legacy_judge_prompt(example: dict[str, Any], prediction: str) -> str:
    return (
        "Imagine you are an intelligent teacher. Thoroughly read the question, "
        "reference answer and the prediction answer to ensure a clear understanding "
        "of the information provided. Assess the correctness of the predictions. "
        "If the prediction answer does not conflict with the reference answer, please "
        'generate "correct". If the prediction answer conflicts with the reference '
        'answer, please generate "incorrect". If the prediction answer is unclear '
        'about the answer, please generate "unclear". \n\nQuestion: '
        f"{example['question']}\nReference answer: {example['gt_answer_details']}"
        f"\nPrediction answer: {prediction}\nOutput:"
    )


def build_yorn_match_prompt(example: dict[str, Any], prediction: str) -> str:
    """Build the current VLMEvalKit YOrN auxiliary matching prompt."""
    template = (
        "You are an AI assistant who will help me to match an answer with two "
        "options of a question. The options are only Yes / No. You are provided "
        "with a question and an answer, and you need to find which option "
        "(Yes / No) is most similar to the answer. If the meaning of all options "
        "are significantly different from the answer, output Unknown. Your should "
        "output a single word among the following 3 choices: Yes, No, Unknown.\n"
        "Example 1: \nQuestion: Is the word in this image 'Hello'?\n"
        "Answer: The word in this image is 'Hello'.\nYour output: Yes\n"
        "Example 2: \nQuestion: Is the word in this image 'Hello'?\n"
        "Answer: The word in this image is not 'Hello'.\nYour output: No\n"
        "Example 3: \nQuestion: {}?\nAnswer: {}\nYour output: "
    )
    return template.format(example["question"], prediction)


def run_yorn_auxeval(
    judge: JudgeClient,
    example: dict[str, Any],
    prediction: str,
    attempts: int = 5,
) -> tuple[str, list[dict[str, Any]]]:
    """Resolve an Unknown answer using VLMEvalKit's retry schedule."""
    if attempts <= 0:
        raise ValueError("--judge-aux-attempts must be positive")
    prompt = build_yorn_match_prompt(example, prediction)
    responses: list[dict[str, Any]] = []
    for attempt in range(attempts):
        temperature = 0.5 * attempt
        response = judge.complete(prompt, temperature=temperature)
        extracted = extract_yes_no(response)
        responses.append(
            {
                "attempt": attempt + 1,
                "temperature": temperature,
                "response": response,
                "extracted": extracted,
            }
        )
        if extracted != "Unknown":
            return extracted, responses
    return "Unknown", responses


def decode_legacy_judge(response: str) -> tuple[int, str]:
    lowered = str(response).lower()
    if "incorrect" in lowered:
        return 0, str(response).strip()
    if "correct" in lowered:
        return 1, str(response).strip()
    return 2, str(response).strip()


def _metric(flags: Iterable[int | bool]) -> dict[str, Any]:
    values = [int(value) for value in flags]
    correct = sum(values)
    return {
        "accuracy": correct / len(values) if values else None,
        "correct": correct,
        "total": len(values),
    }


def _consistency_metric(
    rows: Iterable[dict[str, Any]], fields: tuple[str, ...], score_field: str
) -> dict[str, Any]:
    groups: defaultdict[tuple[str, ...], list[int]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row[field]) for field in fields)
        groups[key].append(int(row[score_field]))
    correct = sum(all(values) for values in groups.values())
    wrong = sum(not any(values) for values in groups.values())
    inconsistent = len(groups) - correct - wrong
    soft_score = (
        sum(sum(values) / len(values) for values in groups.values()) / len(groups)
        if groups
        else None
    )
    return {
        "accuracy": correct / len(groups) if groups else None,
        "correct": correct,
        "inconsistent": inconsistent,
        "wrong": wrong,
        "soft_score": soft_score,
        "total": len(groups),
    }


def _add_hb_avg(
    metric_group: dict[str, Any], *, official_metric: bool = True
) -> None:
    """Add the official macro-average of the three HallusionBench metrics."""
    component_names = ("aAcc", "fAcc", "qAcc")
    components = {
        name: metric_group[name]["accuracy"] for name in component_names
    }
    values = list(components.values())
    metric_group["HB-Avg"] = {
        "score": (
            sum(values) / len(values)
            if all(value is not None for value in values)
            else None
        ),
        "components": components,
        "aggregation": "arithmetic_mean",
        "official_metric": official_metric,
    }


def _vlmevalkit_metric_view(
    rows: Iterable[dict[str, Any]],
    score_field: str = "direct_correct",
    *,
    official_metric: bool = True,
) -> dict[str, Any]:
    """Calculate HallusionBench aggregations over a fixed row set."""
    selected = list(rows)
    pair_fields = ("category", "subcategory", "set_id", "question_id")
    figure_fields = ("category", "subcategory", "set_id", "figure_id")
    view = {
        "row_count": len(selected),
        "prediction_extraction": dict(
            sorted(Counter(str(row["extracted"]) for row in selected).items())
        ),
        "score_field": score_field,
        "aAcc": _metric(row[score_field] for row in selected),
        "fAcc": _consistency_metric(selected, figure_fields, score_field),
        "qAcc": _consistency_metric(selected, pair_fields, score_field),
    }
    _add_hb_avg(view, official_metric=official_metric)
    return view


def _relaxed_decision_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    selected = list(rows)
    return {
        "total": len(selected),
        "strict_correct": sum(int(row["direct_correct"]) for row in selected),
        "semantic_evaluated": sum(
            row.get("semantic_correct") is not None for row in selected
        ),
        "semantic_correct": sum(
            int(row.get("semantic_correct") or 0) for row in selected
        ),
        "semantic_rescued": sum(
            not row["direct_correct"] and row.get("semantic_correct") == 1
            for row in selected
        ),
        "relaxed_correct": sum(int(row["relaxed_correct"]) for row in selected),
    }


def _original_correct(row: dict[str, Any]) -> int:
    state = int(row["judge_state"])
    if row["category"] == "VS" and row["figure_id"] == "0":
        return int(state in {1, 2})
    return int(state == 1)


def calculate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    for row in results:
        row["original_correct"] = _original_correct(row)

    question = _metric(row["original_correct"] for row in results)
    pair_fields = ("category", "subcategory", "set_id", "question_id")
    figure_fields = ("category", "subcategory", "set_id", "figure_id")
    pairs = _consistency_metric(results, pair_fields, "original_correct")
    easy = _consistency_metric(
        (row for row in results if row["visual_input"] != "2"),
        pair_fields,
        "original_correct",
    )
    hard = _consistency_metric(
        (row for row in results if row["visual_input"] == "2"),
        pair_fields,
        "original_correct",
    )
    figure_rows = [
        row
        for row in results
        if not (row["category"] == "VS" and row["figure_id"] == "0")
    ]
    figures = _consistency_metric(figure_rows, figure_fields, "original_correct")

    metrics: dict[str, Any] = {
        "prediction_extraction": dict(
            sorted(Counter(str(row["extracted"]) for row in results).items())
        ),
        "leaderboard": {
            "qAcc": pairs,
            "fAcc": figures,
            "easy_aAcc": easy,
            "hard_aAcc": hard,
            "aAcc": question,
        }
    }
    _add_hb_avg(metrics["leaderboard"])
    # Current VLMEvalKit's ImageYORNDataset defaults to skip_noimg=True, so its
    # normal model-card view contains only the visual rows.  Keep the complete
    # released set as a separate diagnostic because it also includes the 178
    # text-only VS controls.  ``overall`` remains a compatibility alias for the
    # old complete-set output produced by this script.
    full_view = _vlmevalkit_metric_view(results)
    visual_rows = [row for row in results if row["visual_input"] != "0"]
    visual_view = _vlmevalkit_metric_view(visual_rows)
    metrics["vlmevalkit"] = {
        "default_view": "visual_only",
        "full_released_dataset": full_view,
        "visual_only": visual_view,
        "overall": full_view,
    }
    relaxed_fields = [row.get("relaxed_correct") is not None for row in results]
    if any(relaxed_fields) and not all(relaxed_fields):
        raise ValueError("relaxed_correct must be present on every scored row")
    if all(relaxed_fields):
        relaxed_full = _vlmevalkit_metric_view(
            results, "relaxed_correct", official_metric=False
        )
        relaxed_visual = _vlmevalkit_metric_view(
            visual_rows, "relaxed_correct", official_metric=False
        )
        metrics["relaxed_union"] = {
            "default_view": "visual_only",
            "scoring_policy": "strict_correct_or_semantic_correct",
            "official_comparable": False,
            "full_released_dataset": relaxed_full,
            "visual_only": relaxed_visual,
            "overall": relaxed_full,
            "decision_counts": {
                "full_released_dataset": _relaxed_decision_counts(results),
                "visual_only": _relaxed_decision_counts(visual_rows),
            },
        }
    for field in ("category", "subcategory", "visual_input"):
        groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in results:
            groups[str(row[field])].append(row)
        metrics[field] = {
            key: _metric(item["original_correct"] for item in rows)
            for key, rows in sorted(groups.items())
        }
    for category in ("VD", "VS"):
        subset = [row for row in results if row["category"] == category]
        category_figures = [
            row
            for row in subset
            if not (row["category"] == "VS" and row["figure_id"] == "0")
        ]
        metrics["vlmevalkit"][category] = {
            "aAcc": _metric(row["direct_correct"] for row in subset),
            "fAcc": _consistency_metric(subset, figure_fields, "direct_correct"),
            "qAcc": _consistency_metric(subset, pair_fields, "direct_correct"),
        }
        metrics["leaderboard"][category] = {
            "aAcc": _metric(row["original_correct"] for row in subset),
            "fAcc": _consistency_metric(
                category_figures, figure_fields, "original_correct"
            ),
            "qAcc": _consistency_metric(subset, pair_fields, "original_correct"),
            "easy_aAcc": _consistency_metric(
                (row for row in subset if row["visual_input"] != "2"),
                pair_fields,
                "original_correct",
            ),
            "hard_aAcc": _consistency_metric(
                (row for row in subset if row["visual_input"] == "2"),
                pair_fields,
                "original_correct",
            ),
        }
    l2_groups: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        l2_groups[str(row["l2_category"])].append(row)
    metrics["vlmevalkit"]["l2_category"] = {
        key: {
            "aAcc": _metric(row["direct_correct"] for row in rows),
            "fAcc": _consistency_metric(rows, figure_fields, "direct_correct"),
            "qAcc": _consistency_metric(rows, pair_fields, "direct_correct"),
        }
        for key, rows in sorted(l2_groups.items())
    }
    return metrics


def _ground_truth(examples: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    keep = (
        "index",
        "category",
        "subcategory",
        "l2_category",
        "visual_input",
        "set_id",
        "figure_id",
        "question_id",
        "question",
        "gt_answer_details",
        "answer",
    )
    return {row["index"]: {key: row[key] for key in keep} for row in examples}


def run_scoring(args: argparse.Namespace) -> None:
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if args.save_every <= 0:
        raise ValueError("--save-every must be positive")
    predictions = read_json(args.predictions)
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("HallusionBench predictions must be a non-empty JSON array")
    prediction_ids = [str(row["index"]) for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("HallusionBench predictions contain duplicate indices")

    data_file = resolve_data_file(args.data_root, args.data_file)
    ground_truth = _ground_truth(load_examples(args.data_root, args.data_file))
    unknown = set(prediction_ids) - set(ground_truth)
    if unknown:
        raise ValueError(f"Predictions contain unknown indices: {sorted(unknown)[:5]}")
    judge_modes = {
        "legacy_gpt_judge",
        "vlmeval_aux_judge",
        "relaxed_union_judge",
    }
    judge = JudgeClient(args) if args.scoring_mode in judge_modes else None

    scored: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        existing = read_json(args.output)
        if not isinstance(existing, list):
            raise ValueError("Existing HallusionBench score output must be an array")
        scored = {str(row["index"]): row for row in existing}
    elif args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Score output exists; use --resume or --overwrite: {args.output}"
        )
    foreign = set(scored) - set(prediction_ids)
    if foreign:
        raise ValueError(
            f"Resume score file contains indices outside predictions: {sorted(foreign)[:5]}"
        )

    pending: list[dict[str, Any]] = []
    for prediction in predictions:
        sample_id = str(prediction["index"])
        if args.resume and sample_id in scored and "judge_state" in scored[sample_id]:
            if scored[sample_id].get("prediction") != prediction.get("prediction"):
                raise ValueError(f"Prediction changed while resuming index={sample_id}")
            if scored[sample_id].get("scoring_mode") != args.scoring_mode:
                raise ValueError(
                    f"Scoring mode changed while resuming index={sample_id}: "
                    f"{scored[sample_id].get('scoring_mode')!r} -> "
                    f"{args.scoring_mode!r}"
                )
            continue
        pending.append(prediction)

    def score_one(prediction_row: dict[str, Any]) -> dict[str, Any]:
        sample_id = str(prediction_row["index"])
        example = ground_truth[sample_id]
        prediction = str(prediction_row.get("prediction", ""))
        initial_extracted = extract_yes_no(prediction)
        extracted = initial_extracted
        aux_judge_responses = None
        uses_aux_judge = args.scoring_mode in {
            "vlmeval_aux_judge",
            "relaxed_union_judge",
        }
        if uses_aux_judge and extracted == "Unknown":
            assert judge is not None
            extracted, aux_judge_responses = run_yorn_auxeval(
                judge,
                example,
                prediction,
                getattr(args, "judge_aux_attempts", 5),
            )
        direct_correct = int(extracted == example["answer"])
        judge_response = None
        semantic_judge_response = None
        semantic_judge_state = None
        semantic_correct = None
        relaxed_correct = None
        if args.scoring_mode == "relaxed_union_judge":
            assert judge is not None
            if direct_correct:
                relaxed_correct = 1
                judge_state = 1
            else:
                semantic_judge_response = judge.complete(
                    build_legacy_judge_prompt(example, prediction)
                )
                semantic_judge_state, semantic_judge_response = decode_legacy_judge(
                    semantic_judge_response
                )
                semantic_correct = int(semantic_judge_state == 1)
                relaxed_correct = semantic_correct
                judge_state = semantic_judge_state
                judge_response = semantic_judge_response
        elif args.scoring_mode != "legacy_gpt_judge":
            judge_state = direct_correct if extracted != "Unknown" else 2
        else:
            assert judge is not None
            judge_response = judge.complete(
                build_legacy_judge_prompt(example, prediction)
            )
            judge_state, judge_response = decode_legacy_judge(judge_response)
        row = dict(example)
        row.update(
            {
                "prediction": prediction,
                "initial_extracted": initial_extracted,
                "extracted": extracted,
                "direct_correct": direct_correct,
                "judge_state": judge_state,
                "judge_response": judge_response,
                "aux_judge_responses": aux_judge_responses,
                "semantic_judge_response": semantic_judge_response,
                "semantic_judge_state": semantic_judge_state,
                "semantic_correct": semantic_correct,
                "relaxed_correct": relaxed_correct,
                "scoring_mode": args.scoring_mode,
            }
        )
        row["original_correct"] = _original_correct(row)
        return row

    if judge is None:
        scored_rows: Iterable[dict[str, Any]] = map(score_one, pending)
        executor = None
    else:
        if args.judge_concurrency <= 0:
            raise ValueError("--judge-concurrency must be positive")
        executor = futures.ThreadPoolExecutor(max_workers=args.judge_concurrency)
        scored_rows = executor.map(score_one, pending)
    try:
        for ordinal, row in enumerate(scored_rows, 1):
            scored[str(row["index"])] = row
            if ordinal % args.save_every == 0:
                atomic_write_json(
                    args.output,
                    [scored[key] for key in prediction_ids if key in scored],
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    ordered = [scored[sample_id] for sample_id in prediction_ids]
    atomic_write_json(args.output, ordered)
    metrics = calculate_metrics(ordered)
    full_dataset = (
        len(prediction_ids) == EXPECTED_COUNT and set(prediction_ids) == set(ground_truth)
    )
    digest = sha256_file(data_file)
    visual_ground_truth_ids = {
        sample_id
        for sample_id, row in ground_truth.items()
        if row["visual_input"] != "0"
    }
    visual_prediction_ids = {
        sample_id
        for sample_id in prediction_ids
        if ground_truth[sample_id]["visual_input"] != "0"
    }
    complete_visual_subset = visual_prediction_ids == visual_ground_truth_ids
    exact_visual_only_selection = (
        set(prediction_ids) == visual_ground_truth_ids
        and len(prediction_ids) == len(visual_ground_truth_ids)
    )
    aligned_vlmeval_scoring = args.scoring_mode in {
        "vlmeval",
        "vlmeval_aux_judge",
        "relaxed_union_judge",
    }
    metrics["evaluation_protocol"] = {
        "benchmark": "HallusionBench",
        "scoring_mode": args.scoring_mode,
        "prediction_count": len(prediction_ids),
        "visual_prediction_count": len(visual_prediction_ids),
        "text_only_prediction_count": len(prediction_ids) - len(visual_prediction_ids),
        "full_released_dataset": full_dataset,
        "complete_visual_subset": complete_visual_subset,
        "data_md5": md5_file(data_file),
        "data_sha256": digest,
        "official_repository_revision": OFFICIAL_REPOSITORY_REVISION,
        "vlmevalkit_revision": VLMEVALKIT_REVISION,
        "vlmevalkit_default_skip_noimg": True,
        "vlmevalkit_default_metric_view": "vlmevalkit.visual_only",
        "vlmevalkit_full_diagnostic_metric_view": (
            "vlmevalkit.full_released_dataset"
        ),
        "vlmevalkit_scoring_comparable": (
            aligned_vlmeval_scoring
            and complete_visual_subset
            and digest == DATA_SHA256
        ),
        "vlmevalkit_end_to_end_row_selection_comparable": (
            aligned_vlmeval_scoring
            and exact_visual_only_selection
            and digest == DATA_SHA256
        ),
        # Backward-compatible field: this means the scoring view is comparable,
        # not that inference skipped no-image rows before stochastic generation.
        "vlmevalkit_comparable": (
            aligned_vlmeval_scoring
            and complete_visual_subset
            and digest == DATA_SHA256
        ),
        "vlmevalkit_extraction_backend": (
            "exact_matching"
            if args.scoring_mode == "vlmeval"
            else (
                "unknown_only_auxiliary_judge"
                if args.scoring_mode in {"vlmeval_aux_judge", "relaxed_union_judge"}
                else None
            )
        ),
        "vlmevalkit_auxiliary_attempts": (
            getattr(args, "judge_aux_attempts", 5)
            if args.scoring_mode in {"vlmeval_aux_judge", "relaxed_union_judge"}
            else None
        ),
        "semantic_reference_judge_scope": (
            "strict_incorrect_only"
            if args.scoring_mode == "relaxed_union_judge"
            else ("all_answers" if args.scoring_mode == "legacy_gpt_judge" else None)
        ),
        "relaxed_union_policy": (
            "strict_correct_or_semantic_correct"
            if args.scoring_mode == "relaxed_union_judge"
            else None
        ),
        "headline_metric_view": (
            "relaxed_union.visual_only"
            if args.scoring_mode == "relaxed_union_judge"
            else "vlmevalkit.visual_only"
        ),
        "legacy_official_judge_protocol": args.scoring_mode == "legacy_gpt_judge",
        "original_paper_aggregation_applied": True,
        "original_paper_protocol_comparable": False,
        "judge": judge_metadata(args) if judge else None,
        "legacy_same-response_analysis_included": False,
    }
    metrics["inference_run"] = prediction_run_metadata(args.predictions)
    atomic_write_json(args.metrics, metrics)
    def print_view(label: str, view: dict[str, Any]) -> None:
        print(
            f"HallusionBench {label} ({view.get('row_count', len(ordered))} rows): "
            f"qAcc={view['qAcc']['accuracy'] * 100:.2f}% "
            f"fAcc={view['fAcc']['accuracy'] * 100:.2f}% "
            f"aAcc={view['aAcc']['accuracy'] * 100:.2f}% "
            f"HB-Avg={view['HB-Avg']['score'] * 100:.2f}%"
        )

    if args.scoring_mode in {"vlmeval", "vlmeval_aux_judge", "relaxed_union_judge"}:
        if full_dataset:
            print_view(
                "full released diagnostic",
                metrics["vlmevalkit"]["full_released_dataset"],
            )
        if metrics["vlmevalkit"]["visual_only"]["row_count"]:
            print_view(
                "strict VLMEvalKit visual-only",
                metrics["vlmevalkit"]["visual_only"],
            )
        if args.scoring_mode == "relaxed_union_judge":
            print_view(
                "RELAXED strict-or-semantic visual-only (non-official)",
                metrics["relaxed_union"]["visual_only"],
            )
    else:
        print_view("original-paper aggregation", metrics["leaderboard"])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - required for upstream file identity
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_official_json(data_root: Path, examples: list[dict[str, Any]]) -> Path:
    path = data_root.resolve() / "OFFICIAL_HallusionBench.json"
    if not path.is_file():
        raise FileNotFoundError(f"Pinned official annotation JSON does not exist: {path}")
    official = read_json(path)
    if not isinstance(official, list) or len(official) != EXPECTED_COUNT:
        raise ValueError(f"Expected {EXPECTED_COUNT} official annotations: {path}")
    expected = {row["index"]: row for row in examples}
    seen: set[str] = set()
    for row in official:
        sample_id = "_".join(
            str(row[field])
            for field in (
                "category",
                "subcategory",
                "visual_input",
                "set_id",
                "figure_id",
                "question_id",
            )
        )
        if sample_id in seen or sample_id not in expected:
            raise ValueError(f"Unexpected or duplicate official annotation: {sample_id}")
        seen.add(sample_id)
        tsv = expected[sample_id]
        expected_answer = "Yes" if str(row["gt_answer"]) == "1" else "No"
        for official_key, tsv_key in (
            ("category", "category"),
            ("subcategory", "subcategory"),
            ("question", "question"),
            ("gt_answer_details", "gt_answer_details"),
        ):
            if str(row[official_key]) != str(tsv[tsv_key]):
                raise ValueError(
                    f"Official JSON/TSV mismatch for {sample_id}: {official_key}"
                )
        if expected_answer != tsv["answer"]:
            raise ValueError(f"Official JSON/TSV answer mismatch for {sample_id}")
    if seen != set(expected):
        raise ValueError("Official JSON does not cover every TSV example")
    return path


def _validate_image_checksums(data_root: Path, images: dict[str, str]) -> Path:
    path = data_root.resolve() / "IMAGE_SHA256SUMS"
    if not path.is_file():
        raise FileNotFoundError(f"Image checksum file does not exist: {path}")
    recorded: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        prefix = "images/"
        if not relative.startswith(prefix):
            raise ValueError(f"Invalid image checksum path: {relative}")
        recorded[relative[len(prefix) :]] = digest
    if recorded != images:
        raise ValueError("IMAGE_SHA256SUMS does not match TSV image payloads")
    return path


def validate_dataset(args: argparse.Namespace) -> None:
    from PIL import Image

    data_file = resolve_data_file(args.data_root, args.data_file)
    examples = load_examples(args.data_root, args.data_file)
    if len(examples) != EXPECTED_COUNT:
        raise ValueError(f"Expected {EXPECTED_COUNT} examples, found {len(examples)}")
    images: dict[str, str] = {}
    decoded_bytes = 0
    for example in examples:
        path = resolve_image(args.data_root, example)
        if path is None:
            continue
        raw = base64.b64decode(example["image"], validate=True)
        digest = hashlib.sha256(raw).hexdigest()
        relative = str(example["image_path"])
        is_new_image = relative not in images
        if not is_new_image and images[relative] != digest:
            raise ValueError(f"Conflicting embedded image payloads: {relative}")
        images[relative] = digest
        if path.read_bytes() != raw:
            raise ValueError(f"Materialized image does not match TSV: {path}")
        if args.verify_images:
            with Image.open(io.BytesIO(raw)) as image:
                image.verify()
        if is_new_image:
            decoded_bytes += len(raw)
    if len(images) != EXPECTED_UNIQUE_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_UNIQUE_IMAGES} images, found {len(images)}"
        )
    digest = sha256_file(data_file)
    md5_digest = md5_file(data_file)
    official_json = _validate_official_json(args.data_root, examples)
    image_checksums = _validate_image_checksums(args.data_root, images)
    if args.verify_sha256:
        expected_hashes = {
            data_file: DATA_SHA256,
            official_json: OFFICIAL_JSON_SHA256,
            image_checksums: IMAGE_SHA256SUMS_SHA256,
        }
        for path, expected_digest in expected_hashes.items():
            actual_digest = sha256_file(path)
            if actual_digest != expected_digest:
                raise ValueError(
                    f"SHA-256 mismatch for {path}: expected {expected_digest}, "
                    f"got {actual_digest}"
                )
        if md5_digest != DATA_MD5:
            raise ValueError(
                f"MD5 mismatch for {data_file}: expected {DATA_MD5}, got {md5_digest}"
            )
    manifest = {
        "dataset": "HallusionBench",
        "source_url": DATA_URL,
        "file": str(data_file),
        "file_size": data_file.stat().st_size,
        "md5": md5_digest,
        "sha256": digest,
        "examples": len(examples),
        "category": dict(sorted(Counter(x["category"] for x in examples).items())),
        "subcategory": dict(
            sorted(Counter(x["subcategory"] for x in examples).items())
        ),
        "visual_input": dict(
            sorted(Counter(x["visual_input"] for x in examples).items())
        ),
        "answer": dict(sorted(Counter(x["answer"] for x in examples).items())),
        "unique_images": len(images),
        "decoded_image_bytes": decoded_bytes,
        "official_json": str(official_json),
        "official_json_sha256": sha256_file(official_json),
        "image_sha256sums": str(image_checksums),
        "image_sha256sums_sha256": sha256_file(image_checksums),
        "images_verified": bool(args.verify_images),
        "official_repository_revision": OFFICIAL_REPOSITORY_REVISION,
        "vlmevalkit_revision": VLMEVALKIT_REVISION,
    }
    if args.output:
        atomic_write_json(args.output, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Generate HallusionBench predictions")
    add_vllm_arguments(infer)
    infer.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    infer.add_argument("--data-file", type=Path)
    infer.add_argument(
        "--prompt-style",
        choices=("vlmeval_yes_no", "raw"),
        default="raw",
        help="Use the Qwen custom Yes/No prompt or the raw dataset question",
    )
    infer.add_argument(
        "--include-text-only",
        action="store_true",
        help="Also infer the 178 no-image controls; default is 951 visual rows only",
    )
    infer.set_defaults(
        func=run_inference,
        disable_thinking=True,
        enable_thinking=False,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        max_tokens=32768,
        max_model_len=65536,
        min_pixels=65536,
        max_pixels=16777216,
    )

    score = subparsers.add_parser("score", help="Score HallusionBench predictions")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--metrics", type=Path, required=True)
    score.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    score.add_argument("--data-file", type=Path)
    score.add_argument(
        "--scoring-mode",
        choices=(
            "vlmeval",
            "vlmeval_aux_judge",
            "legacy_gpt_judge",
            "relaxed_union_judge",
        ),
        default="relaxed_union_judge",
    )
    score.add_argument(
        "--judge-aux-attempts",
        type=int,
        default=5,
        help="Maximum auxiliary Y/N matching attempts for each Unknown response",
    )
    score.add_argument("--judge-concurrency", type=int, default=1)
    score.add_argument("--save-every", type=int, default=20)
    score.add_argument("--resume", action="store_true")
    score.add_argument("--overwrite", action="store_true")
    add_judge_arguments(score)
    score.set_defaults(func=run_scoring, judge_max_tokens=32)

    validate = subparsers.add_parser("validate", help="Validate local data/images")
    validate.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    validate.add_argument("--data-file", type=Path)
    validate.add_argument("--output", type=Path)
    validate.add_argument("--verify-sha256", action="store_true")
    validate.add_argument("--verify-images", action="store_true")
    validate.set_defaults(func=validate_dataset)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
