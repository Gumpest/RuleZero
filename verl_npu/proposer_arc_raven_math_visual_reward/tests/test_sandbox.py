from __future__ import annotations

import unittest
from pathlib import Path

from proposer_arc_raven_math_visual_reward.sandbox import SandboxConfig, UnsafeCode, run_program, strip_top_level_main_guard, validate_source
from proposer_arc_raven_math_visual_reward.sandbox_worker import _numpy_only_import
from proposer_arc_raven_math_visual_reward.verify import ValidationConfig, validate_candidate, visible_quality_error

COMMON = Path(__file__).resolve().parents[3] / "utils/datazoo/BARC/seeds/common.py"
VALID_CODE = """
def generate_input():
    return np.random.randint(0, 10, size=(5, 5)).tolist()

def main(input_grid):
    return [[(cell + 1) % 10 for cell in row] for row in input_grid]
"""


class SandboxTest(unittest.TestCase):
    def test_ast_rejects_import_and_dunder(self) -> None:
        with self.assertRaises(UnsafeCode):
            validate_source("import os\ndef generate_input(): return [[0]]\ndef main(x): return x")
        with self.assertRaises(UnsafeCode):
            validate_source("def generate_input(): return [[0]]\ndef main(x): return x.__class__")
        with self.assertRaises(UnsafeCode):
            validate_source("def generate_input(): return [[0]]\ndef main(x): show_colored_grid(x); return x")
        with self.assertRaises(UnsafeCode):
            validate_source("payload = np.loadtxt('secret')\ndef generate_input(): return [[0]]\ndef main(x): return x")

    def test_program_is_deterministic_and_validated(self) -> None:
        config = SandboxConfig(COMMON, mode="subprocess", timeout_seconds=10)
        result = run_program(VALID_CODE, [1, 2, 3], config)
        self.assertEqual(result["isolation"], "subprocess")
        self.assertEqual(len(result["examples"]), 3)
        self.assertNotEqual(result["examples"][0]["input"], result["examples"][0]["output"])
        self.assertFalse(result["normalizations"]["stripped_main_guard"])

    def test_exact_top_level_main_guard_is_removed(self) -> None:
        code = """
def generate_input(): return [[0, 1]]
def main(input_grid): return [[1, 0]]
if __name__ == "__main__":
    print(main(generate_input()))
"""
        clean, changed = strip_top_level_main_guard(code)
        self.assertTrue(changed)
        self.assertNotIn("__name__", clean)
        config = SandboxConfig(COMMON, mode="subprocess", timeout_seconds=10)
        result = run_program(code, [1], config)
        self.assertTrue(result["normalizations"]["stripped_main_guard"])

    def test_non_exact_or_nested_main_guard_is_not_removed(self) -> None:
        cases = (
            "def generate_input(): return [[0]]\ndef main(x): return x\nif __name__ != '__main__': pass",
            "def generate_input(): return [[0]]\ndef main(x): return x\nif __name__ == '__main__': pass\nelse: pass",
            "def generate_input():\n    if __name__ == '__main__': pass\n    return [[0]]\ndef main(x): return x",
        )
        for code in cases:
            clean, changed = strip_top_level_main_guard(code)
            self.assertFalse(changed)
            self.assertEqual(clean, code)
            with self.assertRaises(UnsafeCode):
                validate_source(clean)

    def test_numpy_lazy_import_is_allowed_but_general_import_is_not(self) -> None:
        code = """
def generate_input():
    return [[0, 1], [0, 0]]
def main(input_grid):
    grid = np.array(input_grid, dtype=int)
    rows = np.where((grid != 0).any(axis=1))[0]
    grid[int(rows[0]), 0] = 2
    return grid.tolist()
"""
        config = SandboxConfig(COMMON, mode="subprocess", timeout_seconds=10)
        result = run_program(code, [1], config)
        self.assertEqual(result["examples"][0]["output"], [[2, 1], [0, 0]])
        with self.assertRaisesRegex(ImportError, "sandbox blocked internal import"):
            _numpy_only_import("os")

    def test_candidate_materialization(self) -> None:
        config = SandboxConfig(COMMON, mode="subprocess", timeout_seconds=10)
        validation = ValidationConfig(
            train_pairs=3,
            test_pairs=1,
            hidden_pairs=2,
            min_changed_pairs=6,
            min_unique_inputs=6,
            min_unique_outputs=1,
        )
        raw = {
            "candidate_id": "cand_0000000",
            "plan_id": 0,
            "variant": 0,
            "plan": {"description": "constant marker"},
            "description": "constant marker",
            "code": VALID_CODE,
        }
        task = validate_candidate(raw, config, validation, seed=17)
        self.assertEqual(len(task["task"]["train"]), 3)
        self.assertEqual(len(task["task"]["test"]), 1)
        self.assertEqual(len(task["hidden_validation"]["seeds"]), 6)

    def test_visible_quality_filters(self) -> None:
        def task(outputs, test_input=None):
            pairs = [
                {"input": [[index]], "output": output}
                for index, output in enumerate(outputs[:3])
            ]
            return {
                "train": pairs,
                "test": [{"input": test_input or [[9]], "output": outputs[3]}],
            }

        diverse = [[[1, 2]], [[2, 3]], [[3, 4]], [[4, 5]]]
        self.assertIsNone(visible_quality_error(task(diverse)))
        self.assertEqual(visible_quality_error(task(diverse, test_input=[[4, 5]])), "test input equals test output")
        self.assertEqual(
            visible_quality_error(task([[[1]], [[2]], [[3]], [[4]]])),
            "all visible outputs are single-color grids",
        )
        self.assertIn(
            "insufficient visible output diversity",
            visible_quality_error(task([[[1, 2]], [[1, 2]], [[1, 2]], [[2, 3]]])),
        )


if __name__ == "__main__":
    unittest.main()
