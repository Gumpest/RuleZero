"""ARC modality separation, paired evaluation, selection, and generation credit."""

import asyncio
import copy
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow.parquet as pq

from proposer_arc_raven_math_visual_reward.arc_prompts import build_solver_input
from proposer_arc_raven_math_visual_reward.arc_scoring import bridging_reward, paired_rates
from proposer_arc_raven_math_visual_reward.pipeline import (
    _balanced_frontier, _is_frontier, _write_jsonl, build_parser, export, score,
)
from proposer_arc_raven_math_visual_reward.rl import candidate_reward, export_groups
from proposer_arc_raven_math_visual_reward.tests.arc_fixtures import paired_score


class PairedClient:
    def __init__(self, k_t=8, k_v=4, fail_text=False):
        self.k_t, self.k_v, self.fail_text = k_t, k_v, fail_text
        self.calls = []
        self.captured = []

    async def complete(self, messages, sampling, seed=None, enable_thinking=None):
        modality = "visual" if isinstance(messages[0]["content"], list) else "text"
        self.calls.append((modality, seed, sampling, enable_thinking))
        if modality == "text" and self.fail_text:
            raise RuntimeError("text worker unavailable")
        index = (seed - 2_000_042) % sampling_count
        correct = index < (self.k_t if modality == "text" else self.k_v)
        return ['\\boxed{[["A"]]}' if correct else 'invalid answer']

    async def complete_with_trajectories(self, messages, sampling, seed=None):
        self.captured.append("visual" if isinstance(messages[0]["content"], list) else "text")
        responses = await self.complete(messages, sampling, seed)
        return [{"text": r, "prompt_ids": [1, 2], "response_ids": [seed],
                 "response_mask": [1], "rollout_log_probs": [-.1],
                 "stop_reason": "completed", "source_global_step": 0} for r in responses]


sampling_count = 8
TASK = {"train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[0]], "output": [[1]]}]}


def score_args(output):
    args = build_parser().parse_args(["score", "--output-dir", str(output), "--solver-samples", "8", "--seed", "42"])
    args.source_global_step = 0
    args.require_trajectory_cache = True
    return args


class PromptParityTest(unittest.TestCase):
    def test_approved_v3_text_and_rendered_images(self):
        # Golden hashes generated independently by analysis/protocol.py.
        task = {"train": [{"input": [[0, 1, 9], [2, 3, 4]], "output": [[5, 6], [7, 8], [9, 0]]}],
                "test": [{"input": [[8, 7, 6]], "output": [[5]]}]}
        expected = {
            "text": "b60e860c5ef348bcf399a14540876b8a6b1788f910d5736c1082b7015b72627f",
            "visual": "b726fea1684a7eaff274ce759a785a5bbc9ae2776c7cf3a150378481be96be48",
        }
        for modality in ("text", "visual"):
            row = build_solver_input(task, modality)
            prompt = row["prompt"][0]["content"]
            self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(), expected[modality])
            if modality == "visual":
                self.assertNotIn("Python List:", prompt)
                self.assertNotIn("ASCII Grid:", prompt)
                self.assertEqual([hashlib.sha256(i["bytes"]).hexdigest() for i in row["images"]], [
                    "1341aeab41d9b735f52ecf1c48d3b8aab4e6726c17c6a53d7d4adfee8ef8b4dc",
                    "a9d5ec64d709570d9a4cc5b8ba0cbe63afd8b25248b4eeffa0b46d25f14526c0",
                    "a594e5ab21e44ae024b07628d78351c543c2d004a1ff1b17d04d9a8962ddc6c3",
                ])
            else:
                self.assertEqual(row["images"], [])
            hidden = copy.deepcopy(task)
            hidden["test"][0].pop("output")
            self.assertEqual(build_solver_input(hidden, modality), row)


class BridgingRewardTest(unittest.TestCase):
    def test_endpoints_gap_and_intermediate_peak(self):
        for t, v, expected in ((1, 0, 0), (1, 1, 0), (.5, .75, 0), (.5, .5, 0),
                               (1, .5, 1), (.75, .375, .5625), (.5, .25, .25)):
            self.assertAlmostEqual(bridging_reward(t, v), expected)
        for t in (.25, .5, .75, 1):
            peak = bridging_reward(t, t / 2)
            self.assertTrue(all(bridging_reward(t, i / 100) <= peak for i in range(101)))
        for t, v in ((-1, 0), (1, 2), (float("nan"), .5)):
            with self.assertRaises(ValueError):
                bridging_reward(t, v)

    def test_arc_dispatch_and_non_arc_regression(self):
        candidate = {"candidate_id": "a", "status": "ok"}
        for k_v in range(9):
            record = paired_score(k_t=6, k_v=k_v)
            self.assertEqual(candidate_reward(candidate, {}, {"a": record}),
                             4 * k_v / 8 * max((6 - k_v) / 8, 0))
            for task in ("iraven_mesh", "dynamath"):
                self.assertEqual(candidate_reward(candidate, {}, {"a": record}, task=task),
                                 1 - k_v / 8 if 0 < k_v < 8 else -.5)
        legacy = {"status": "ok", "successes": 4, "samples": 8}
        self.assertIsNone(candidate_reward(candidate, {}, {"a": legacy}))
        corrupt = paired_score()
        corrupt["modalities"]["text"]["attempts"][0]["seed"] += 1
        self.assertIsNone(paired_rates(corrupt))

    def test_visual_eligibility_is_independent_of_reward(self):
        args = SimpleNamespace(task_type="arc", solver_samples=8, frontier_min=1, frontier_max=6)
        for k_t in (0, 4, 8):
            for k_v in range(9):
                self.assertEqual(_is_frontier(args, paired_score(k_t, k_v)), 0 < k_v < 8)
        self.assertFalse(_is_frontier(args, paired_score(n=4, k_t=4, k_v=2)))
        args.task_type = "iraven_mesh"
        self.assertFalse(_is_frontier(args, paired_score(k_v=7)))
        args.task_type = "dynamath"
        self.assertFalse(_is_frontier(args, paired_score(k_v=7)))

    def test_family_caps_rank_by_bridging(self):
        def item(key, t, v, family="f"):
            return {"task_id": key, "task_hash": key, "family_id": family,
                    "difficulty": paired_score(t, v)}
        items = [item("near_half_zero_gap", 4, 4), item("peak", 8, 4), item("seven", 8, 7),
                 item("other_family", 0, 7, "g")]
        picked = _balanced_frontier(items, 10, 8, max_per_family=2, prefer_bridging=True)
        self.assertEqual([x["task_id"] for x in picked], ["peak", "other_family", "seven"])

    def test_arc_planner_averages_children_including_zero_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = SimpleNamespace(output_dir=output, task_type="arc", source_global_step=0,
                                   programs_per_plan=2, plans_per_group=2)
            def row(**fields):
                return {"trajectory_file": "cache", "trajectory_sha256": "hash", "status": "ok", **fields}
            _write_jsonl(output / "plans.jsonl", [row(plan_id=0), row(plan_id=1)])
            _write_jsonl(output / "raw_candidates.jsonl", [
                row(candidate_id="a", plan_id=0), row(candidate_id="b", plan_id=0),
                row(candidate_id="c", plan_id=1), row(candidate_id="d", plan_id=1, status="parse_error"),
            ])
            _write_jsonl(output / "difficulty.jsonl", [paired_score(candidate_id="a"),
                           paired_score(0, 7, candidate_id="b"), paired_score(8, 8, candidate_id="c")])
            export_groups(args)
            groups = {g["uid"]: [s["reward"] for s in g["samples"]]
                      for g in json.loads((output / "proposer_train.json").read_text())["groups"]}
            self.assertEqual(groups["arc:coder:0"], [1, 0])
            self.assertEqual(groups["arc:coder:1"], [0, -1])
            self.assertEqual(groups["arc:planner:0"], [.5, -.5])

    def test_export_keeps_seven_of_eight_and_zero_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = build_parser().parse_args(["export", "--output-dir", tmp, "--min-accepted", "1", "--val-fraction", "0"])
            args.memory_file, args.run_id = output / "memory.json", "test"
            verified, scores = [], []
            for k_v in (0, 4, 7, 8):
                key = str(k_v)
                verified.append({"task_id": key, "candidate_id": key, "family_id": key, "task_hash": key, "task": TASK})
                scores.append(paired_score(0, k_v, task_id=key, candidate_id=key))
            _write_jsonl(output / "verified_tasks.jsonl", verified)
            _write_jsonl(output / "difficulty.jsonl", scores)
            with patch("proposer_arc_raven_math_visual_reward.pipeline.quality_error", return_value=None):
                result = export(args)
            self.assertEqual((result["accepted"], result["hard"], result["easy"]), (2, 1, 1))
            rows = pq.read_table(output / "accepted_train.parquet").to_pylist()
            self.assertEqual({r["extra_info"]["solver_successes"] for r in rows}, {4, 7})
            self.assertTrue(all("Python List:" not in r["prompt"][0]["content"] for r in rows))


class PairedEvaluationTest(unittest.IsolatedAsyncioTestCase):
    async def test_matched_seeds_settings_visual_cache_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, client = Path(tmp), PairedClient(k_t=6, k_v=3)
            _write_jsonl(output / "verified_tasks.jsonl", [{"task_id": "a", "candidate_id": "a", "task": TASK}])
            args = score_args(output)
            result = await score(args, client)
            self.assertEqual((result["scored"], result["frontier"]), (1, 1))
            record = json.loads((output / "difficulty.jsonl").read_text())
            self.assertEqual(paired_rates(record), (.75, .375))
            self.assertEqual(record["visual_bridging_reward"], .5625)
            self.assertEqual(sorted(c[1:] for c in client.calls if c[0] == "text"),
                             sorted(c[1:] for c in client.calls if c[0] == "visual"))
            self.assertEqual(client.captured, ["visual"] * 8)
            cache_path = Path(record["trajectory_file"])
            cache = json.loads(gzip.decompress(cache_path.read_bytes()))
            self.assertEqual(cache["modality"], "visual")
            self.assertEqual(len(cache["responses"]), 8)
            self.assertNotIn("trajectory_file", record["modalities"]["text"])
            await score(args, client)
            self.assertEqual(len(client.calls), 16)
            # Even a matching checksum cannot legitimize the wrong branch.
            cache["modality"] = "text"
            cache_path.write_bytes(gzip.compress(json.dumps(cache).encode()))
            record["trajectory_sha256"] = hashlib.sha256(cache_path.read_bytes()).hexdigest()
            _write_jsonl(output / "difficulty.jsonl", [record])
            await score(args, client)
            self.assertEqual(len(client.calls), 32)

    async def test_incomplete_text_cannot_supply_reward_and_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, client = Path(tmp), PairedClient(fail_text=True)
            _write_jsonl(output / "verified_tasks.jsonl", [{"task_id": "a", "candidate_id": "a", "task": TASK}])
            args = score_args(output)
            await score(args, client)
            record = json.loads((output / "difficulty.jsonl").read_text())
            self.assertEqual(record["status"], "partial")
            self.assertEqual(record["modalities"]["visual"]["status"], "ok")
            self.assertEqual(record["successes"], 4)
            self.assertIsNone(record["visual_bridging_reward"])
            self.assertIsNone(candidate_reward({"candidate_id": "a", "status": "ok"}, {}, {"a": record}))
            client.fail_text = False
            await score(args, client)
            self.assertEqual(len(client.calls), 32)
            # Legacy mixed-modality runs are rejected before requests begin.
            (output / "solver_protocol.json").write_text('{"version": 5}')
            with self.assertRaisesRegex(ValueError, "solver protocol changed"):
                await score(args, client)
            self.assertEqual(len(client.calls), 32)
