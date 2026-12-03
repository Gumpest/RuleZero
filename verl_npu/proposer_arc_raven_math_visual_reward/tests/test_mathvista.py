from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from proposer_arc_raven_math_visual_reward.evolve import Config, fixed_validation
from proposer_arc_raven_math_visual_reward.mathvista import (
    MATHVISTA_BENCHMARK,
    MATHVISTA_DATA_REVISION,
    MATHVISTA_DATA_SOURCE,
    MATHVISTA_EVALUATOR_REVISION,
    MATHVISTA_SCORING_PROTOCOL,
    build_validation_table,
    normalize_extracted_answer,
    reward_score,
    validate_source,
)
from proposer_arc_raven_math_visual_reward.preflight import check_parquet
from proposer_arc_raven_math_visual_reward.reward import compute_score


def validation_settings():
    return {
        "benchmark": MATHVISTA_BENCHMARK,
        "split": "testmini",
        "data_revision": MATHVISTA_DATA_REVISION,
        "evaluator_revision": MATHVISTA_EVALUATOR_REVISION,
        "scoring_protocol": MATHVISTA_SCORING_PROTOCOL,
    }


def write_raw_mathvista(path: Path):
    schema = pa.schema(
        [
            pa.field("pid", pa.string()),
            pa.field("decoded_image", pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])),
            pa.field("choices", pa.list_(pa.string())),
            pa.field("precision", pa.float64()),
            pa.field("answer", pa.string()),
            pa.field("question_type", pa.string()),
            pa.field("answer_type", pa.string()),
            pa.field(
                "metadata",
                pa.struct(
                    [
                        pa.field("source", pa.string()),
                        pa.field("category", pa.string()),
                        pa.field("task", pa.string()),
                    ]
                ),
            ),
            pa.field("query", pa.string()),
        ]
    )
    rows = [
        {
            "pid": "1",
            "decoded_image": {"bytes": b"image-one", "path": "1.jpg"},
            "choices": None,
            "precision": 1.0,
            "answer": "1.2",
            "question_type": "free_form",
            "answer_type": "float",
            "metadata": {"source": "SciBench", "category": "math-targeted-vqa", "task": "qa"},
            "query": "Hint: give one decimal place.\nQuestion: What is the value?",
        },
        {
            "pid": "2",
            "decoded_image": {"bytes": b"image-two", "path": "2.png"},
            "choices": ["red", "green", "blue"],
            "precision": None,
            "answer": "green",
            "question_type": "multi_choice",
            "answer_type": "text",
            "metadata": {"source": "ChartQA", "category": "general-vqa", "task": "qa"},
            "query": "Hint: give the option letter.\nQuestion: Which color?",
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


class MathVistaDataTest(unittest.TestCase):
    def test_raw_testmini_is_converted_to_verl_multimodal_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "testmini.parquet"
            write_raw_mathvista(source)
            self.assertEqual(validate_source(source, expected_rows=2), 2)
            table = build_validation_table(source)
            rows = table.to_pylist()

        self.assertEqual(table.num_rows, 2)
        self.assertEqual(rows[0]["data_source"], MATHVISTA_DATA_SOURCE)
        self.assertEqual(rows[0]["ability"], "mathvista")
        self.assertTrue(rows[0]["prompt"][0]["content"].startswith("<image>\nHint:"))
        self.assertEqual(rows[0]["images"], [{"bytes": b"image-one"}])
        ground_truth = json.loads(rows[1]["reward_model"]["ground_truth"])
        self.assertEqual(ground_truth["choices"], ["red", "green", "blue"])
        self.assertEqual(ground_truth["answer"], "green")
        self.assertEqual(rows[1]["extra_info"]["task_id"], "mathvista/2")
        self.assertEqual(rows[1]["extra_info"]["scoring_protocol"], MATHVISTA_SCORING_PROTOCOL)

    def test_fixed_validation_converts_before_length_filter_and_freezes_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "testmini.parquet"
            write_raw_mathvista(source)
            config = Config(
                output_dir=str(root / "out"),
                val_file=str(source),
                expected_val_rows=2,
                validation=validation_settings(),
            )
            data = OmegaConf.create({"max_prompt_length": 16384})
            measured = {"kept": 2, "kept_indices": [0, 1]}
            with patch("proposer_arc_raven_math_visual_reward.evolve.prompt_length_report", return_value=measured) as measure:
                result = fixed_validation(config, "model", data)
                fixed_validation(config, "model", data)

            self.assertEqual(measure.call_count, 1)
            self.assertEqual(check_parquet(result), 2)
            self.assertEqual(
                set(pq.read_table(result, columns=["data_source"])["data_source"].to_pylist()),
                {MATHVISTA_DATA_SOURCE},
            )
            report = json.loads((root / "out" / "validation_lengths.json").read_text())
            self.assertEqual(report["protocol"]["benchmark"], MATHVISTA_BENCHMARK)
            self.assertEqual(report["source"], str(source))
            self.assertFalse((root / "out" / ".mathvista_validation_input.tmp.parquet").exists())


class MathVistaRewardTest(unittest.TestCase):
    @staticmethod
    def ground_truth(answer, *, choices=None, question_type="free_form", answer_type="integer", precision=None):
        return json.dumps(
            {
                "pid": "test",
                "answer": answer,
                "choices": choices or [],
                "question_type": question_type,
                "answer_type": answer_type,
                "precision": precision,
            }
        )

    def test_reference_normalization_semantics(self):
        choices = ["red", "green", "blue"]
        self.assertEqual(normalize_extracted_answer("B", choices, "multi_choice", "text", None), "green")
        self.assertEqual(normalize_extracted_answer("(C) blue", choices, "multi_choice", "text", None), "blue")
        self.assertEqual(normalize_extracted_answer("grean", choices, "multi_choice", "text", None), "green")
        self.assertEqual(normalize_extracted_answer("12.9", None, "free_form", "integer", None), "12")
        self.assertEqual(normalize_extracted_answer("1.255", None, "free_form", "float", 2), "1.25")
        self.assertEqual(normalize_extracted_answer("[1, 2]", None, "free_form", "list", None), "[1, 2]")

    def test_local_reward_extracts_answer_types(self):
        integer = reward_score("Reasoning. Final answer: 12.9", self.ground_truth("12"))
        floating = reward_score(
            r"Therefore \boxed{1.255}",
            self.ground_truth("1.25", answer_type="float", precision=2),
        )
        choice_gt = self.ground_truth(
            "green", choices=["red", "green", "blue"], question_type="multi_choice", answer_type="text"
        )
        choice = reward_score(r"The answer is \boxed{B}.", choice_gt)
        choice_text = reward_score("green", choice_gt)
        embedded_letter_gt = self.ground_truth(
            "sample A", choices=["same", "sample A", "sample B"],
            question_type="multi_choice", answer_type="text",
        )
        embedded_letter = reward_score("sample A", embedded_letter_gt)
        wrong = reward_score(r"The answer is \boxed{A}.", choice_gt)

        self.assertEqual(integer["score"], 1.0)
        self.assertEqual(floating["pred"], "1.25")
        self.assertEqual(choice["accuracy_reward"], 1.0)
        self.assertEqual(choice_text["accuracy_reward"], 1.0)
        self.assertEqual(embedded_letter["accuracy_reward"], 1.0)
        self.assertEqual(wrong["score"], 0.0)

    def test_reward_dispatch_uses_mathvista_without_changing_arc(self):
        ground_truth = self.ground_truth(
            "green", choices=["red", "green"], question_type="multi_choice", answer_type="text"
        )
        result = compute_score(MATHVISTA_DATA_SOURCE, r"\boxed{B}", ground_truth)
        self.assertEqual(result["score"], 1.0)
        arc = compute_score("arc", r'\boxed{[["A"]]}', '[["A"]]')
        self.assertEqual(arc["accuracy_reward"], 1.0)


if __name__ == "__main__":
    unittest.main()
