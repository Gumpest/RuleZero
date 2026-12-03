from __future__ import annotations

import copy
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from proposer_arc_raven_math_visual_reward.memory import TaskMemory, family_id, structural_hash, task_fingerprint
from proposer_arc_raven_math_visual_reward.pipeline import main


CODE = """def generate_input():
    return np.random.randint(0, 10, size=(5, 5)).tolist()
def main(grid):
    return [[(cell + 1) % 10 for cell in row] for row in grid]
"""


class MemoryTest(unittest.TestCase):
    def test_instance_symmetries_and_different_rules(self):
        task = {"train": [{"input": [[0, 1], [2, 0]], "output": [[1, 0], [0, 2]]}],
                "test": [{"input": [[2, 1]], "output": [[1, 2]]}]}
        changed = copy.deepcopy(task)
        mapping = {0: 5, 1: 9, 2: 4}
        for pairs in changed.values():
            for pair in pairs:
                for key, grid in pair.items():
                    pair[key] = [[mapping[cell] for cell in row] for row in zip(*grid[::-1])]
        self.assertEqual(task_fingerprint(task), task_fingerprint(changed))
        changed["test"][0]["output"][0][0] = 7
        self.assertNotEqual(task_fingerprint(task), task_fingerprint(changed))
        self.assertEqual(structural_hash(CODE), structural_hash(CODE.replace("grid", "input_grid")))
        self.assertNotEqual(structural_hash(CODE), structural_hash(CODE.replace("cell + 1", "cell + 2")))

    def test_dedup_survives_new_round_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            memory = root / "memory.json"
            for number in (1, 2, 3):
                directory = root / str(number)
                directory.mkdir()
                raw = {"candidate_id": "cand_0000000", "plan_id": 0, "variant": 0,
                       "plan": {"description": "increment colors"}, "status": "ok",
                       "code": (CODE if number == 1 else CODE.replace("grid", "input_grid")
                                if number == 2 else CODE.replace("cell", "color").replace("row", "line"))}
                (directory / "raw_candidates.jsonl").write_text(json.dumps(raw) + "\n")
                args = ["verify", "--output-dir", str(directory), "--memory-file", str(memory),
                        "--seed", str(number * 100), "--sandbox", "subprocess", "--verify-workers", "1"]
                main(args)
                main(args)
            self.assertEqual(len(TaskMemory(memory).records), 1)
            rejected = (root / "2/rejected_candidates.jsonl").read_text().splitlines()
            self.assertEqual(len(rejected), 1)
            self.assertEqual(json.loads(rejected[0])["error"], "duplicate_structural_hash")
            behavior_rejected = json.loads((root / "3/rejected_candidates.jsonl").read_text())
            self.assertEqual(behavior_rejected["error"], "duplicate_behavior_hash")

    def test_feedback_keeps_origin_and_score_without_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            item = {"task_id": "a", "description": "reflect a shape",
                    "family_id": family_id({"description": "reflect a shape"}), "code": CODE}
            score = {"status": "ok", "success_rate": 0.5, "attempts": ["secret answer"]}
            TaskMemory(path).update([item], {"a": score}, "round_1", "model_1")
            memory = TaskMemory(path)
            self.assertEqual(memory.context("round_1", 0), [])
            context = memory.context("round_2", 0)
            self.assertEqual(context[0]["model_path"], "model_1")
            self.assertNotIn("secret answer", json.dumps(context))
            memory.update([item], {}, "round_1", "model_1")
            self.assertEqual(TaskMemory(path).records["a"]["difficulty"]["success_rate"], 0.5)
