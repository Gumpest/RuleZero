from __future__ import annotations

from io import BytesIO
import unittest

from PIL import Image

from proposer_arc_raven_math_visual_reward.arc import make_verl_record, parse_symbol_grid, solver_exact, symbol_grid_json
from proposer_arc_raven_math_visual_reward.verl_client import solver_messages


class ArcTextTest(unittest.TestCase):
    def test_symbol_round_trip_and_box_preference(self) -> None:
        grid = [[0, 1, 9], [2, 3, 4]]
        encoded = symbol_grid_json(grid)
        self.assertEqual(encoded, '[[".","A","I"],["B","C","D"]]')
        response = 'scratch [["I"]] final \\boxed{' + encoded + "}"
        self.assertEqual(parse_symbol_grid(response), grid)

    def test_invalid_answer_is_not_exact(self) -> None:
        exact, parsed, error = solver_exact("not a grid", [[1]])
        self.assertFalse(exact)
        self.assertIsNone(parsed)
        self.assertIsNotNone(error)

    def test_solver_and_training_receive_identical_text_and_pngs(self) -> None:
        task = {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]], "output": [[1]]}],
        }
        row = make_verl_record({"task": task, "task_id": "t", "family_id": "f", "task_hash": "h"}, 0)
        messages = solver_messages(task)
        self.assertEqual([message["role"] for message in messages], ["user"])
        blocks = messages[0]["content"]
        restored_prompt = "".join(b["text"] if b["type"] == "text" else "<image>" for b in blocks)
        restored_images = [b["image"] for b in blocks if b["type"] == "image"]
        self.assertEqual(restored_prompt, row["prompt"][0]["content"])
        for actual, original in zip(restored_images, row["images"], strict=True):
            expected = Image.open(BytesIO(original["bytes"]))
            self.assertEqual(actual.size, expected.size)
            self.assertEqual(actual.tobytes(), expected.tobytes())
        task["test"][0]["output"] = [[9, 9]]
        changed = solver_messages(task)
        changed_prompt = "".join(
            block["text"] if block["type"] == "text" else "<image>"
            for block in changed[0]["content"]
        )
        self.assertEqual(restored_prompt, changed_prompt, "test labels must never enter the prompt")


if __name__ == "__main__":
    unittest.main()
