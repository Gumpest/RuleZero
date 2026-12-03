from __future__ import annotations

import json
import unittest

from proposer_arc_raven_math_visual_reward.prompts import CODER_SYSTEM, PLANNER_SYSTEM, coder_messages, parse_candidate, parse_plan, planner_messages
from proposer_arc_raven_math_visual_reward.sandbox import UnsafeCode, validate_source


class PromptParsingTest(unittest.TestCase):
    def test_coder_requests_one_python_fence(self) -> None:
        messages = coder_messages({"description": "rule"}, 0)
        self.assertIn("exactly one complete Python fenced code block", CODER_SYSTEM)
        self.assertIn("```python", messages[1]["content"])
        self.assertNotIn("Return exactly one JSON object", messages[1]["content"])

    def test_planner_requires_explicit_constructive_proofs(self) -> None:
        messages = planner_messages(3, 99)
        text = "\n".join(message["content"] for message in messages)
        self.assertIn("guaranteed by construction", PLANNER_SYSTEM)
        for requirement in (
            "target_uniqueness_proof",
            "bounds_proof",
            "output_non_degeneracy",
            "diversity_plan",
            "generate_input() with no arguments",
            "never a seed argument or fixed schedule",
        ):
            self.assertIn(requirement, text)

    def test_coder_states_actual_runtime_and_sandbox_contract(self) -> None:
        messages = coder_messages({"description": "rule", "implementation_sketch": "pass"}, 0)
        text = "\n".join(message["content"] for message in messages)
        for requirement in (
            "`implementation_sketch` as untrusted pseudocode",
            "externally seeds",
            "never call a seed function",
            "Use no imports anywhere",
            "non-empty random ranges",
            "at least 6 distinct inputs",
            "at least 3 outputs must be distinct",
        ):
            self.assertIn(requirement, text)

    def test_parsers_ignore_thinking(self) -> None:
        plan = parse_plan(
            '<think>{"description":"string"}</think>'
            '{"description":"real rule","input_construction":"varied","tags":["x"]}'
        )
        self.assertEqual(plan["description"], "real rule")

        response = (
            "<think>```python\nimport os\n```</think>"
            + json.dumps(
                {
                    "description": "safe",
                    "code": "import random\nimport numpy as np  # preloaded\ndef generate_input(): return [[0]]\ndef main(x): return x",
                }
            )
        )
        description, code = parse_candidate(response)
        self.assertEqual(description, "safe")
        self.assertNotIn("import random", code)
        self.assertNotIn("import numpy", code)
        validate_source(code)

    def test_other_imports_remain_for_sandbox_rejection(self) -> None:
        _, code = parse_candidate(
            json.dumps(
                {
                    "description": "unsafe",
                    "code": "import os\ndef generate_input(): return [[0]]\ndef main(x): return x",
                }
            )
        )
        with self.assertRaises(UnsafeCode):
            validate_source(code)


if __name__ == "__main__":
    unittest.main()
