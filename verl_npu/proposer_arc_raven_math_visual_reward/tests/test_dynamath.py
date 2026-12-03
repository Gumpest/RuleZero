from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from proposer_arc_raven_math_visual_reward.dynamath import (
    build_prompt,
    parse_answer,
    reward_score,
    solver_exact,
)
from proposer_arc_raven_math_visual_reward.dynamath_dsl import math_task, normalize_spec, semantic_family
from proposer_arc_raven_math_visual_reward.dynamath_pipeline import (
    _conditional_normalized_entropy,
    audit_freedom_contract,
    solver_cohort,
    validate_candidate,
)
from proposer_arc_raven_math_visual_reward.dynamath_prompts import (
    FREE_SEMANTIC_AXES,
    SEMANTIC_AXES,
    contract_error,
    design_envelope,
    planner_messages,
)
from proposer_arc_raven_math_visual_reward.dynamath_render import render_bundle, style_counterfactual
from proposer_arc_raven_math_visual_reward.dynamath_sandbox import (
    DynaMathSandboxConfig,
    run_dynamath_program,
    validate_dynamath_source,
)
from proposer_arc_raven_math_visual_reward.evolve import Config
from proposer_arc_raven_math_visual_reward.pipeline import (
    _read_jsonl,
    _write_jsonl,
    build_parser,
    export,
    score,
    verify,
)
from proposer_arc_raven_math_visual_reward.rl import candidate_reward
from proposer_arc_raven_math_visual_reward.sandbox import UnsafeCode


PROGRAM = """def build_task(rng):
    return math_task("geometry", "rectangle_area", -2, 3, "medium", "blue", "grid")
"""


def v3_fixture(seed=20260902, condition=0):
    envelope = design_envelope(condition, seed + condition)
    spec = {
        **envelope["locked"],
        **{field: values[0] for field, values in envelope["choices"].items()},
    }
    plan = {
        key: envelope[key] for key in ("slot_id", "freedom_score", "locked", "choices")
    }
    code = (
        "def build_task(rng):\n"
        f"    return math_task({spec['topic']!r}, {spec['rule']!r}, "
        f"{spec['multiplier']!r}, {spec['offset']!r}, {spec['value_band']!r}, "
        f"{spec['palette']!r}, {spec['layout']!r})\n"
    )
    return envelope, spec, plan, code


class DynaMathDslTest(unittest.TestCase):
    def test_exact_vocabulary_and_semantic_family(self) -> None:
        spec = normalize_spec(math_task("chart", "bar_mean", 2, -3, "small", "green", "grid"))
        self.assertEqual(spec["rule"], "bar_mean")
        self.assertNotIn("palette", semantic_family(spec))
        with self.assertRaises(ValueError):
            normalize_spec(math_task("chart", "rectangle_area"))
        with self.assertRaises(ValueError):
            normalize_spec(math_task("geometry", "rectangle_area", 0))

    def test_renderer_demo_query_and_style_counterfactual(self) -> None:
        spec = normalize_spec(math_task("geometry", "rectangle_area", -2, 3, "medium", "blue", "grid"))
        first = render_bundle(spec, 123, 3)
        second = render_bundle(spec, 123, 3)
        self.assertEqual(first["bundle_hash"], second["bundle_hash"])
        answers = [item["answer"] for item in first["demos"]] + [first["query"]["answer"]]
        self.assertEqual(len(set(answers)), 4)
        self.assertTrue(all(item["image_png"] for item in first["demos"]))
        self.assertTrue(style_counterfactual(spec, 123)["answers_invariant"])

    def test_all_trusted_families_render(self) -> None:
        families = (
            ("geometry", "rectangle_area"),
            ("geometry", "rectangle_perimeter"),
            ("geometry", "triangle_area"),
            ("geometry", "right_triangle_hypotenuse"),
            ("chart", "bar_sum"),
            ("chart", "bar_range"),
            ("chart", "bar_max"),
            ("chart", "bar_mean"),
            ("function", "line_slope"),
            ("function", "line_intercept"),
            ("function", "line_value"),
        )
        for index, (topic, rule) in enumerate(families):
            with self.subTest(rule=rule):
                task = render_bundle(math_task(topic, rule, 2, 1, "medium", "purple", "plain"), 900 + index)
                self.assertEqual(len(task["demos"]), 3)


class DynaMathV3PromptTest(unittest.TestCase):
    def test_contract_has_exactly_three_of_five_free_axes(self) -> None:
        envelope, spec, _, _ = v3_fixture()
        self.assertEqual(len(SEMANTIC_AXES), 5)
        self.assertEqual(len(FREE_SEMANTIC_AXES), 3)
        self.assertEqual(envelope["freedom_score"], "3/5")
        self.assertIsNone(contract_error(spec, envelope))
        self.assertIn(
            "locked field value_band",
            contract_error({**spec, "value_band": "not-a-band"}, envelope),
        )
        self.assertIn("free field offset", contract_error({**spec, "offset": 99}, envelope))

    def test_first_1000_envelopes_are_balanced_and_hide_anchor(self) -> None:
        run_seed = 20261024
        envelopes = [design_envelope(index, run_seed + index) for index in range(1000)]
        anchors = {}
        bands = {}
        styles = {}
        for envelope in envelopes:
            anchor = envelope["coverage_anchor_rule"]
            anchors[anchor] = anchors.get(anchor, 0) + 1
            locked = envelope["locked"]
            bands[locked["value_band"]] = bands.get(locked["value_band"], 0) + 1
            style = (locked["palette"], locked["layout"])
            styles[style] = styles.get(style, 0) + 1
            self.assertGreaterEqual(len(envelope["choices"]["rule"]), 3)
            self.assertEqual(len(envelope["choices"]["multiplier"]), 3)
            self.assertEqual(len(set(envelope["choices"]["offset"])), 5)
        self.assertLessEqual(max(anchors.values()) - min(anchors.values()), 1)
        self.assertLessEqual(max(bands.values()) - min(bands.values()), 1)
        self.assertLessEqual(max(styles.values()) - min(styles.values()), 1)
        rendered = "\n".join(message["content"] for message in planner_messages(3, run_seed + 3))
        self.assertNotIn("coverage_anchor_rule", rendered)

    def test_effective_freedom_conditions_on_the_offered_menu(self) -> None:
        collapsed = {
            ("a", "b", "c"): Counter({0: 100}),
            ("b", "c", "a"): Counter({0: 100}),
        }
        balanced = {
            ("a", "b", "c"): Counter({0: 20, 1: 20, 2: 20}),
            ("b", "c", "a"): Counter({0: 10, 1: 10, 2: 10}),
        }
        self.assertEqual(_conditional_normalized_entropy(collapsed), 0.0)
        self.assertAlmostEqual(_conditional_normalized_entropy(balanced), 1.0)

    def test_solver_cohort_order_is_frozen_after_scoring_starts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            _, spec, plan, _ = v3_fixture(seed=9)
            rows = [
                {
                    "task_id": f"task-{index}",
                    "candidate_id": f"cand_{index:07d}",
                    "plan_id": 0,
                    "plan": plan,
                    "spec": spec,
                }
                for index in range(2)
            ]
            _write_jsonl(output / "verified_tasks.jsonl", rows)
            args = argparse.Namespace(output_dir=output, seed=9, plans_per_group=1)
            audit_freedom_contract(args)
            self.assertEqual([row["task_id"] for row in solver_cohort(args)], ["task-0", "task-1"])
            (output / "difficulty.jsonl").touch()
            _write_jsonl(
                output / "solver_eligible_v3.jsonl",
                [{"task_id": "task-1"}, {"task_id": "task-0"}],
            )
            with self.assertRaisesRegex(ValueError, "protocol changed"):
                solver_cohort(args)


class DynaMathPromptRewardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.task = render_bundle(
            math_task("chart", "bar_range", -2, 3, "medium", "green", "grid"), 44
        )

    def test_prompt_preserves_demo_answer_correspondence(self) -> None:
        prompt = build_prompt(self.task)
        for index, demo in enumerate(self.task["demos"], 1):
            self.assertIn(f"Demonstration {index} answer: {demo['answer']}", prompt)
        self.assertEqual(prompt.count("<image>"), 4)

    def test_strict_boxed_integer_reward(self) -> None:
        self.assertEqual(parse_answer(r"reasoning \boxed{-12}"), "-12")
        self.assertIsNone(parse_answer("-12"))
        self.assertEqual(solver_exact(r"\boxed{7}", "7"), (True, "7", None))
        self.assertEqual(reward_score(r"\boxed{7}", "7")["score"], 1.0)
        self.assertEqual(reward_score("7", "7")["score"], 0.0)


class DynaMathSandboxTest(unittest.TestCase):
    def test_static_policy(self) -> None:
        validate_dynamath_source(PROGRAM)
        with self.assertRaises(UnsafeCode):
            validate_dynamath_source("import os\ndef build_task(rng): return math_task('geometry', 'rectangle_area')")
        with self.assertRaises(UnsafeCode):
            validate_dynamath_source("def build_task(rng):\n    return open('/tmp/x')")

    def test_isolated_execution_and_hidden_audits(self) -> None:
        result = run_dynamath_program(
            PROGRAM,
            [100, 200, 300, 400],
            DynaMathSandboxConfig(mode="subprocess", validation_seeds=4, demo_count=3),
        )
        self.assertEqual(result["spec"]["rule"], "rectangle_area")
        self.assertEqual(len(result["validation"]), 4)
        self.assertTrue(result["style_counterfactual"]["images_changed"])

    def test_candidate_materialization(self) -> None:
        args = argparse.Namespace(
            seed=11,
            sandbox="subprocess",
            sandbox_timeout=30,
            sandbox_cpu_seconds=20,
            sandbox_memory_mb=1024,
            dynamath_validation_seeds=4,
            dynamath_demo_count=3,
        )
        _, spec, plan, code = v3_fixture(seed=args.seed)
        raw = {
            "candidate_id": "cand_0000001",
            "plan_id": 0,
            "variant": 0,
            "plan": plan,
            "code": code,
        }
        item = validate_candidate(raw, args)
        self.assertEqual(item["task_type"], "dynamath")
        self.assertEqual(item["task"]["rule"], spec["rule"])
        self.assertEqual(item["choice_ranks"], {field: 0 for field in FREE_SEMANTIC_AXES})
        self.assertEqual(item["hidden_validation"]["demo_count"], 3)

    def test_candidate_contract_violation_is_rejected(self) -> None:
        args = argparse.Namespace(
            seed=11,
            sandbox="subprocess",
            sandbox_timeout=30,
            sandbox_cpu_seconds=20,
            sandbox_memory_mb=1024,
            dynamath_validation_seeds=4,
            dynamath_demo_count=3,
            plans_per_group=1,
        )
        _, _, plan, code = v3_fixture(seed=args.seed)
        with self.assertRaisesRegex(Exception, "plan field choices"):
            validate_candidate({
                "candidate_id": "cand_0000001",
                "plan_id": 0,
                "variant": 0,
                "plan": {**plan, "choices": {**plan["choices"], "offset": [99]}},
                "code": code,
            }, args)


class _OutcomeClient:
    def __init__(self, successes):
        self.remaining = successes
        self.calls = 0

    async def complete(self, messages, sampling, seed=None, enable_thinking=True):
        del messages, sampling, seed, enable_thinking
        self.calls += 1
        exact = self.remaining > 0
        self.remaining -= 1
        return [r"\boxed{7}" if exact else r"\boxed{0}"]


class _SeedClient:
    def __init__(self):
        self.seeds = []

    async def complete(self, messages, sampling, seed=None, enable_thinking=True):
        del messages, sampling, enable_thinking
        self.seeds.append(seed)
        return [r"\boxed{7}"]


class _ConcurrencyClient:
    def __init__(self, release_at: int):
        self.release_at = release_at
        self.active = 0
        self.max_active = 0
        self.release = asyncio.Event()

    async def complete(self, messages, sampling, seed=None, enable_thinking=True):
        del messages, sampling, seed, enable_thinking
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.active >= self.release_at:
            self.release.set()
        await self.release.wait()
        self.active -= 1
        return [r"\boxed{7}"]


class DynaMathIntegrationTest(unittest.TestCase):
    def test_config_accepts_dynamath(self) -> None:
        config = Config(
            tasks={"dynamath": {
                "candidates": 8,
                "dynamath_demo_count": 3,
                "dynamath_validation_seeds": 4,
                "feedback_repair": False,
            }},
            min_accepted=1,
            max_accepted=8,
            proposer_batch_size=8,
            pipeline={"programs_per_plan": 2, "plans_per_group": 2, "solver_samples": 4, "top_p": 1.0},
        )
        config.validate()

    def test_score_uses_only_normal_samples_and_shared_proposer_reward(self) -> None:
        for successes, expected_reward in (
            (4, -.5), (3, .25), (2, .5), (1, .75), (0, -.5),
        ):
            with (
                self.subTest(successes=successes),
                tempfile.TemporaryDirectory() as directory,
            ):
                output = Path(directory)
                item = {
                    "task_id": "math-1",
                    "candidate_id": "cand_0000001",
                    "task": {"query": {"answer": "7"}},
                }
                _, spec, plan, _ = v3_fixture()
                item.update(plan_id=0, plan=plan, spec=spec, family_id="family-1")
                _write_jsonl(output / "verified_tasks.jsonl", [item])
                args = build_parser().parse_args([
                    "score",
                    "--task-type", "dynamath",
                    "--output-dir", str(output),
                    "--solver-samples", "4",
                    "--frontier-max", "3",
                    "--solver-max-tokens", "16",
                ])
                args.run_id = str(output)
                client = _OutcomeClient(successes)
                with patch("proposer_arc_raven_math_visual_reward.pipeline.task_solver_messages", return_value=[]):
                    result = asyncio.run(score(args, client))
                self.assertEqual(result["scored"], 1)
                self.assertEqual(result["frontier"], int(0 < successes < 4))
                self.assertEqual(client.calls, 4)
                record = _read_jsonl(output / "difficulty.jsonl")[0]
                self.assertEqual(record["status"], "ok")
                self.assertEqual(len(record["attempts"]), 4)
                self.assertEqual(record["successes"], successes)
                self.assertFalse(any(
                    key.startswith(("dependency_", "corrupted_demo_", "control_")) for key in record
                ))
                self.assertNotIn("proposer_reward", record)
                candidate = {"candidate_id": "cand_0000001", "status": "ok"}
                self.assertEqual(candidate_reward(candidate, {}, {"cand_0000001": record}, task="dynamath"), expected_reward)

    def test_collapsed_choice_policy_fails_the_effective_freedom_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            _, spec, plan, _ = v3_fixture()
            _write_jsonl(output / "verified_tasks.jsonl", [
                {
                    "task_id": f"math-{index}",
                    "candidate_id": f"cand_{index:07d}",
                    "plan_id": 0,
                    "plan": plan,
                    "spec": spec,
                    "task": {"query": {"answer": "7"}},
                    "family_id": f"family-{index}",
                }
                for index in range(100)
            ])
            args = build_parser().parse_args([
                "score",
                "--task-type", "dynamath",
                "--output-dir", str(output),
            ])
            args.run_id = str(output)
            with self.assertRaisesRegex(RuntimeError, "effective Coder freedom"):
                asyncio.run(score(args, _SeedClient()))

    def test_score_resume_preserves_frozen_global_seed_indices(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            _, spec, plan, _ = v3_fixture()
            rows = [
                {
                    "task_id": f"math-{index}",
                    "candidate_id": f"cand_{index:07d}",
                    "plan_id": 0,
                    "plan": plan,
                    "spec": spec,
                    "task": {"query": {"answer": "7"}},
                    "family_id": "family-1",
                }
                for index in range(2)
            ]
            _write_jsonl(output / "verified_tasks.jsonl", rows)
            args = build_parser().parse_args([
                "score",
                "--task-type", "dynamath",
                "--output-dir", str(output),
                "--solver-samples", "2",
                "--frontier-max", "2",
                "--solver-max-tokens", "16",
            ])
            args.run_id = str(output)
            with (
                patch("proposer_arc_raven_math_visual_reward.pipeline.task_solver_messages", return_value=[]),
                patch("proposer_arc_raven_math_visual_reward.pipeline.task_solver_exact", return_value=(True, "7", None)),
            ):
                asyncio.run(score(args, _SeedClient()))
                first = _read_jsonl(output / "difficulty.jsonl")
                _write_jsonl(
                    output / "difficulty.jsonl",
                    [record for record in first if record["task_id"] == "math-0"],
                )
                resumed = _SeedClient()
                asyncio.run(score(args, resumed))
            self.assertEqual(
                sorted(resumed.seeds),
                sorted([
                    args.seed + 2_000_000 + 2,
                    args.seed + 2_000_000 + 3,
                ]),
            )

    def test_score_submits_all_pending_candidates_before_collecting_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            _, spec, plan, _ = v3_fixture()
            _write_jsonl(output / "verified_tasks.jsonl", [
                {
                    "task_id": f"math-{index}",
                    "candidate_id": f"cand_{index:07d}",
                    "plan_id": 0,
                    "plan": plan,
                    "spec": spec,
                    "task": {"query": {"answer": "7"}},
                    "family_id": f"family-{index}",
                }
                for index in range(3)
            ])
            args = build_parser().parse_args([
                "score",
                "--task-type", "dynamath",
                "--output-dir", str(output),
                "--solver-samples", "1",
                "--frontier-max", "1",
            ])
            args.run_id = str(output)
            client = _ConcurrencyClient(release_at=3)
            with (
                patch("proposer_arc_raven_math_visual_reward.pipeline.task_solver_messages", return_value=[]),
                patch("proposer_arc_raven_math_visual_reward.pipeline.task_solver_exact", return_value=(True, "7", None)),
            ):
                asyncio.run(score(args, client))
            self.assertEqual(client.max_active, 3)

    def test_low_frontier_capacity_exports_available_tasks_without_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            _, spec, plan, _ = v3_fixture()
            item = {
                "task_id": "math-0",
                "candidate_id": "cand_0000000",
                "plan_id": 0,
                "plan": plan,
                "spec": spec,
                "family_id": "family-1",
                "task_hash": "task-hash-0",
                "task": render_bundle(spec, 123, 3),
            }
            _write_jsonl(output / "verified_tasks.jsonl", [item])
            args = build_parser().parse_args([
                "export",
                "--task-type", "dynamath",
                "--output-dir", str(output),
                "--solver-samples", "4",
                "--frontier-max", "3",
                "--min-accepted", "2",
                "--max-accepted", "2",
            ])
            args.run_id = str(output)
            audit_freedom_contract(args)
            solver_cohort(args)
            _write_jsonl(output / "difficulty.jsonl", [{
                "task_id": item["task_id"],
                "candidate_id": item["candidate_id"],
                "status": "ok",
                "successes": 2,
                "samples": 4,
            }])
            with patch("proposer_arc_raven_math_visual_reward.pipeline.TaskMemory.update"):
                result = export(args)
            self.assertEqual(result["accepted"], 1)
            self.assertIsNotNone(result["warning"])
            self.assertEqual(len(_read_jsonl(output / "accepted_tasks.jsonl")), 1)

    def test_verify_and_parquet_export_dispatch(self) -> None:
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            _, _, plan, code = v3_fixture()
            raw = {
                "candidate_id": "cand_0000001",
                "plan_id": 0,
                "variant": 0,
                "plan": plan,
                "code": code,
                "status": "ok",
            }
            duplicate = {**raw, "candidate_id": "cand_0000002", "variant": 1}
            _write_jsonl(output / "raw_candidates.jsonl", [raw, duplicate])
            verify_args = build_parser().parse_args([
                "verify", "--task-type", "dynamath", "--output-dir", str(output),
                "--sandbox", "subprocess", "--verify-workers", "1",
            ])
            verify_args.run_id = str(output)
            summary = verify(verify_args)
            self.assertEqual(summary["verified_total"], 1)
            self.assertEqual(summary["rejected_new"], 1)
            item = _read_jsonl(output / "verified_tasks.jsonl")[0]
            rejected = _read_jsonl(output / "rejected_candidates.jsonl")[0]
            self.assertEqual(item["choice_ranks"], {field: 0 for field in FREE_SEMANTIC_AXES})
            self.assertEqual(rejected["validation_stage"], "duplicate")
            self.assertEqual(rejected["choice_ranks"], item["choice_ranks"])
            solver_cohort(verify_args)
            _write_jsonl(output / "difficulty.jsonl", [{
                "task_id": item["task_id"],
                "candidate_id": item["candidate_id"],
                "status": "ok",
                "successes": 2,
                "samples": 4,
                "success_rate": 0.5,
                # Legacy dependency metadata does not restrict frontier admission.
                "dependency_successes": 0,
            }])
            export_args = build_parser().parse_args([
                "export", "--task-type", "dynamath", "--output-dir", str(output),
                "--solver-samples", "4", "--frontier-min", "1", "--frontier-max", "3",
                "--min-accepted", "1", "--max-accepted", "1",
            ])
            export_args.run_id = str(output)
            exported = export(export_args)
            self.assertEqual(exported["train"], 1)
            row = pq.read_table(output / "accepted_train.parquet").to_pylist()[0]
            self.assertEqual(row["data_source"], "qwen35_online_dynamath")
            self.assertEqual(len(row["images"]), 4)
            self.assertEqual(row["prompt"][0]["content"].count("<image>"), 4)


if __name__ == "__main__":
    unittest.main()
