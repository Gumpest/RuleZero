from __future__ import annotations

import base64
import importlib.util
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import pyarrow.parquet as pq

from proposer_arc_raven_math_visual_reward.evolve import Config
from proposer_arc_raven_math_visual_reward.raven import answer_letter, parse_choice, reward_score
from proposer_arc_raven_math_visual_reward.raven_dsl import normalize_spec, raven_task, rule
from proposer_arc_raven_math_visual_reward.pipeline import build_parser, main, repair
from proposer_arc_raven_math_visual_reward.raven_pipeline import validate_candidate, verify as verify_raven
from proposer_arc_raven_math_visual_reward.raven_prompts import (
    CODER_SYSTEM,
    PLANNER_SYSTEM,
    REPAIR_SYSTEM,
    coder_messages,
    planner_messages,
    repair_messages,
)
from proposer_arc_raven_math_visual_reward.raven_sandbox import (
    RavenProgramError, RavenSandboxConfig, run_raven_program, validate_raven_source,
)
from proposer_arc_raven_math_visual_reward.rl import candidate_reward
from proposer_arc_raven_math_visual_reward.rounds import _merge_proposer_indices, _proportional_quotas
from proposer_arc_raven_math_visual_reward.sandbox import UnsafeCode


ROOT = Path(__file__).resolve().parents[3]
GENERATOR = ROOT / "utils/I-RAVEN-Mesh"
COMMIT = "2c2630f8ed1c5427c1bda2e196db61b7756be0ec"
PROGRAM = '''def build_task(rng):
    base = component(
        rule("Constant", "Number"),
        rule("Constant", "Type"),
        rule("Constant", "Size"),
        rule("Constant", "Color"),
    )
    step = rng.choice([-1, 1])
    return raven_task(
        "center_single",
        [base],
        rule("Progression", "Number", step),
        ["mesh.Number", "0.Type", "0.Size"],
    )
'''

HELPER_PROGRAM = '''def build_task(rng):
    def constant(attribute):
        return rule("Constant", attribute)
    components = []
    components.append(component(
        constant("Number"), constant("Type"), constant("Size"), constant("Color")
    ))
    copied = components.copy()
    extra = []
    extra.extend(copied)
    mapping = {"components": extra}
    components = mapping.get("components")
    order = [2, 1]
    order.sort(reverse=False)
    return raven_task(
        "center_single", components, rule("Progression", "Number", rng.choice([-1, 1])),
        ["mesh.Number", "0.Type", "0.Size"],
    )
'''


class RavenPromptContractTest(unittest.TestCase):
    def test_first_pass_prompt_preserves_the_audited_exact_contract(self):
        for requirement in (
            "The vocabulary below is exhaustive",
            "Constant: every attribute; no value",
            "Arithmetic: Number, Position, Size, or Color",
            "never Type",
            "Distribute_Three: every attribute; no value",
            "distractor must use the Mesh rule's own attribute",
        ):
            self.assertIn(requirement, PLANNER_SYSTEM)

        planner = "\n".join(message["content"] for message in planner_messages(2, 17))
        self.assertIn('"number_position": {"name": "Constant"', planner)
        self.assertIn("Use null only when the chosen", planner)
        self.assertIn("finite set such as [-1, 1] instead of null", planner)

        for requirement in (
            "The functions rule, component, and raven_task are preloaded",
            "Constant: any exact attribute; omit value",
            "Distribute_Three: any exact attribute; omit value",
            "A configuration describes one or two rule templates, not eight panels",
            "The Mesh distractor must match the Mesh rule attribute exactly",
        ):
            self.assertIn(requirement, CODER_SYSTEM)
        coder = "\n".join(message["content"] for message in coder_messages({"description": "x"}))
        self.assertIn("Silently audit the final source itself, not just the plan", coder)

    def test_repair_prompt_keeps_preloaded_api_and_known_valid_shape(self):
        for requirement in (
            "Constant on Number or Position, no value",
            "Distribute_Three on Type",
            "raven_task takes exactly the four arguments shown above",
            "it creates exactly eight choices internally",
            "The three DSL functions are preloaded: call them but never redefine them",
            "def build_task(rng):",
            'rule("Constant", "Number")',
        ):
            self.assertIn(requirement, REPAIR_SYSTEM)

        messages = repair_messages(
            {"plan": {"description": "x"}, "code": "def build_task(rng): return bad()"},
            {"validation_stage": "dsl", "error": "wrong component count"},
        )
        text = "\n".join(message["content"] for message in messages)
        self.assertIn("Verifier stage: dsl", text)
        self.assertIn("Exact verifier error: wrong component count", text)
        self.assertIn("def build_task(rng): return bad()", text)


class RavenContractTest(unittest.TestCase):
    def test_choice_contract_and_reward(self):
        self.assertEqual(answer_letter(7), "H")
        self.assertEqual(parse_choice(r"work \boxed{8}"), "H")
        self.assertIsNone(parse_choice("H"))
        self.assertEqual(reward_score(r"\boxed{H}", "H")["score"], 1.0)
        self.assertEqual(reward_score("H", "H")["score"], 0.0)

    def test_dsl_rejects_non_eight_choice_constructions(self):
        spec = raven_task(
            "center_single",
            [{
                "number_position": rule("Constant", "Number"),
                "type": rule("Constant", "Type"),
                "size": rule("Constant", "Size"),
                "color": rule("Constant", "Color"),
            }],
            rule("Progression", "Number", 1),
            ["mesh.Number", "0.Type", "0.Size"],
        )
        self.assertEqual(normalize_spec(spec)["choices"], 8)
        with self.assertRaisesRegex(ValueError, "exactly three"):
            normalize_spec({**spec, "distractors": ["mesh.Number", "0.Type"]})
        with self.assertRaisesRegex(ValueError, "fixed to exactly 8"):
            normalize_spec({**spec, "choices": 4})

    def test_generated_code_is_restricted_to_the_dsl(self):
        validate_raven_source(PROGRAM)
        validate_raven_source(HELPER_PROGRAM)
        with self.assertRaises(UnsafeCode):
            validate_raven_source("import os\n" + PROGRAM)
        with self.assertRaises(UnsafeCode):
            validate_raven_source(PROGRAM.replace("step = rng.choice", "step = rng.__class__"))
        with self.assertRaises(UnsafeCode):
            validate_raven_source(HELPER_PROGRAM.replace("components.append", "components.pop"))
        with self.assertRaises(UnsafeCode):
            validate_raven_source(HELPER_PROGRAM.replace("rng.choice", "rng.shuffle"))
        with self.assertRaises(UnsafeCode):
            validate_raven_source(HELPER_PROGRAM.replace(
                "components = []", "alias = constant\n    components = []"
            ).replace("constant(\"Number\")", "alias(\"Number\")"))

    @unittest.skipUnless((GENERATOR / "I-RAVEN/main.py").is_file(), "official generator unavailable")
    def test_validation_stage_and_cross_seed_family_invariant(self):
        config = RavenSandboxConfig(
            generator_root=GENERATOR, mode="subprocess", timeout_seconds=30,
            cpu_seconds=20, memory_mb=2048, validation_seeds=4,
        )
        bad_call = PROGRAM.replace(
            'rule("Constant", "Color"),',
            'rule("Constant", "Color"),\n        rule("Constant", "Color"),',
            1,
        )
        with self.assertRaises(RavenProgramError) as failure:
            run_raven_program(bad_call, [1, 2, 3, 5], config)
        self.assertEqual(failure.exception.validation_stage, "python")

        with self.assertRaises(RavenProgramError) as failure:
            run_raven_program(PROGRAM.replace("[base]", "[base, base]"), [1, 2, 3, 5], config)
        self.assertEqual(failure.exception.validation_stage, "dsl")

        drifting = PROGRAM.replace(
            'rule("Progression", "Number", step)',
            'rule("Progression", rng.choice(["Number", "Position"]), step)',
        )
        with self.assertRaises(RavenProgramError) as failure:
            run_raven_program(drifting, [1, 2, 3, 5], config)
        self.assertEqual(failure.exception.validation_stage, "family")

    def test_task_config_and_candidate_ratio(self):
        config = Config(tasks={
            "arc": {"candidates": 1000},
            "iraven_mesh": {
                "candidates": 4000,
                "raven_generator_root": str(GENERATOR),
                "raven_generator_commit": COMMIT,
            },
        }, train_mix_ratio={"arc": 1, "iraven_mesh": 4})
        config.validate()
        self.assertEqual(_proportional_quotas(1000, {"arc": 1000, "iraven_mesh": 4000}), {
            "arc": 200,
            "iraven_mesh": 800,
        })

    def test_merged_proposer_groups_have_task_scoped_uids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = {name: root / name for name in ("arc", "iraven_mesh")}
            for name, output in outputs.items():
                output.mkdir()
                (output / "proposer_train.json").write_text(json.dumps({
                    "version": 1,
                    "source_step": 0,
                    "groups": [{"role": "coder", "uid": "coder:0", "samples": []}],
                }))
            target = root / "proposer_train.json"
            summary = _merge_proposer_indices(outputs, target, 0)
            groups = json.loads(target.read_text())["groups"]
            self.assertEqual([group["uid"] for group in groups], ["arc:coder:0", "iraven_mesh:coder:0"])
            self.assertEqual(summary["proposer_groups"], {"planner": 0, "coder": 2})

    def test_shared_reward_dispatches_raven(self):
        path = ROOT / "verl_npu/proposer_arc_raven_math_visual_reward/reward.py"
        spec = importlib.util.spec_from_file_location("shared_arc_reward", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        result = module.compute_score("qwen35_online_iraven_mesh", r"\boxed{C}", "C")
        self.assertEqual(result["accuracy_reward"], 1.0)
        self.assertEqual(result["score"], 1.0)
    @unittest.skipUnless((GENERATOR / "I-RAVEN/main.py").is_file(), "official generator unavailable")
    def test_official_generator_materialization(self):
        args = SimpleNamespace(
            seed=20260902,
            raven_validation_seeds=4,
            raven_generator_root=GENERATOR,
            raven_generator_commit=COMMIT,
            sandbox="subprocess",
            sandbox_timeout=120.0,
            sandbox_cpu_seconds=60,
            sandbox_memory_mb=2048,
        )
        raw = {
            "candidate_id": "cand_0000000",
            "plan_id": 0,
            "variant": 0,
            "status": "ok",
            "code": PROGRAM,
            "plan": {"description": "constant objects and a progressing mesh"},
        }
        item = validate_candidate(raw, args)
        self.assertEqual(item["task_type"], "iraven_mesh")
        self.assertEqual(item["hidden_validation"]["choices"], 8)
        self.assertEqual(len(item["hidden_validation"]["task_hashes"]), 4)
        self.assertGreaterEqual(len(set(item["hidden_validation"]["targets"])), 2)
        self.assertIn(item["task"]["target"], range(8))
        for key in ("context_png", "choices_png"):
            image = Image.open(BytesIO(base64.b64decode(item["task"][key])))
            self.assertEqual(image.format, "PNG")


class FeedbackRepairTest(unittest.IsolatedAsyncioTestCase):
    async def test_repair_is_solver_only_and_keeps_first_pass_reward(self):
        class Client:
            async def complete(self, messages, sampling, seed=None, enable_thinking=None):
                self.messages = messages
                return [f"```python\n{PROGRAM}```"]

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            original = {
                "candidate_id": "cand_0000000",
                "plan_id": 0,
                "variant": 0,
                "status": "ok",
                "plan": {"description": "test"},
                "code": "def build_task(rng):\n    return bad()",
                "trajectory_file": "original.json.gz",
                "trajectory_sha256": "original-sha",
            }
            (output / "raw_candidates.jsonl").write_text(json.dumps(original) + "\n")
            rejection = {
                "candidate_id": original["candidate_id"],
                "validation_stage": "dsl",
                "error": "wrong component count",
            }
            (output / "rejected_candidates.jsonl").write_text(json.dumps(rejection) + "\n")
            args = build_parser().parse_args([
                "all", "--task-type", "iraven_mesh", "--output-dir", directory,
                "--feedback-repair", "--verify-workers", "1",
            ])
            args.run_id = directory
            args.memory_file = output / "memory.json"

            result = await repair(args, Client())
            self.assertEqual(result, {"targeted": 1, "records": 1, "valid_code": 1})
            repaired = json.loads((output / "repair_candidates.jsonl").read_text())
            self.assertEqual(repaired["parent_candidate_id"], original["candidate_id"])
            self.assertEqual(repaired["candidate_id"], "repair1_0000000")
            self.assertNotIn("trajectory_file", repaired)
            self.assertEqual(json.loads((output / "raw_candidates.jsonl").read_text()), original)

            repair_score = {
                repaired["candidate_id"]: {"status": "ok", "samples": 8, "successes": 2}
            }
            self.assertEqual(candidate_reward(original, {original["candidate_id"]: rejection}, repair_score), -0.8)

            def materialize(record, _args):
                suffix = record["candidate_id"]
                return {
                    "candidate_id": suffix,
                    "task_id": "task_" + suffix,
                    "task_type": "iraven_mesh",
                    "family_id": "family_" + suffix,
                    "description": "test",
                    "parent_task_ids": [],
                    "program_hash": "program_" + suffix,
                    "structural_hash": "structural_" + suffix,
                    "behavior_hash": "behavior_" + suffix,
                    "task_hash": "task_hash_" + suffix,
                    "task_fingerprint": "fingerprint_" + suffix,
                    "generator": {},
                }

            with (
                patch("proposer_arc_raven_math_visual_reward.raven_pipeline.validate_generator", return_value="generator-sha"),
                patch("proposer_arc_raven_math_visual_reward.raven_pipeline.validate_candidate", side_effect=materialize),
            ):
                verified = verify_raven(args)
            self.assertEqual(verified["accepted_new"], 1)
            record = json.loads((output / "verified_tasks.jsonl").read_text())
            self.assertEqual(record["candidate_id"], repaired["candidate_id"])


class RavenClient:
    def __init__(self):
        self.solver_calls = 0

    async def complete(self, messages, sampling, seed=None, enable_thinking=None):
        del seed, enable_thinking
        system = messages[0]["content"]
        if isinstance(system, str) and "design one valid" in system:
            return [json.dumps({
                "description": "constant objects and a progressing mesh",
                "configuration": "center_single",
                "component_rules": "all ordinary attributes are constant",
                "mesh_rule": "Progression on Number",
                "distractor_plan": ["mesh.Number", "0.Type", "0.Size"],
            })]
        if isinstance(system, str) and "complete free-form Python program" in system:
            return [f"```python\n{PROGRAM}```" for _ in range(sampling.n)]
        if isinstance(system, list):
            choice = "ABCDEFGH"[self.solver_calls % 8]
            self.solver_calls += 1
            return [f"\\boxed{{{choice}}}"]
        raise AssertionError(system)

    async def complete_with_trajectories(self, messages, sampling, seed=None, enable_thinking=None):
        responses = await self.complete(messages, sampling, seed, enable_thinking)
        return [{
            "text": response,
            "prompt_ids": [1, 2],
            "response_ids": [3],
            "response_mask": [1],
            "rollout_log_probs": [-0.1],
            "stop_reason": "completed",
            "source_global_step": 0,
        } for response in responses]


class RavenPipelineTest(unittest.TestCase):
    @unittest.skipUnless((GENERATOR / "I-RAVEN/main.py").is_file(), "official generator unavailable")
    def test_offline_pipeline_exports_two_image_eight_choice_task(self):
        with tempfile.TemporaryDirectory() as directory:
            result = main([
                "all",
                "--task-type", "iraven_mesh",
                "--output-dir", directory,
                "--model", "fake-qwen",
                "--num-candidates", "1",
                "--programs-per-plan", "1",
                "--verify-workers", "1",
                "--sandbox", "subprocess",
                "--sandbox-timeout", "120",
                "--sandbox-cpu-seconds", "60",
                "--raven-generator-root", str(GENERATOR),
                "--raven-generator-commit", COMMIT,
                "--solver-samples", "8",
                "--min-accepted", "1",
                "--max-accepted", "1",
            ], client=RavenClient())
            self.assertEqual(result, 0)
            row = pq.read_table(Path(directory) / "accepted_train.parquet").to_pylist()[0]
            self.assertEqual(row["data_source"], "qwen35_online_iraven_mesh")
            self.assertEqual(len(row["images"]), 2)
            self.assertIn(row["reward_model"]["ground_truth"], "ABCDEFGH")
            self.assertEqual(row["extra_info"]["solver_successes"], 1)


if __name__ == "__main__":
    unittest.main()
