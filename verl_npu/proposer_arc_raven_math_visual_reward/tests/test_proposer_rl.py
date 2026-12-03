"""Outcome credit, policy provenance, and mixed-role PPO contracts."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import torch
from omegaconf import OmegaConf

from proposer_arc_raven_math_visual_reward.evolve import Config, file_digest
from proposer_arc_raven_math_visual_reward.pipeline import _record_map, _write_json, _write_json_gz, _write_jsonl, build_parser, generate
from proposer_arc_raven_math_visual_reward.rl import (
    DYNAMATH_SEMANTIC_DIVERSITY_WEIGHT, REJECTION_REWARDS, candidate_reward, export_groups,
    load_solver_trajectory, load_trajectory, merge_batches, save_trajectory, select_samples,
    weight_proposer_advantages,
)
from proposer_arc_raven_math_visual_reward.tests.test_pipeline import FakeClient
from proposer_arc_raven_math_visual_reward.tests.arc_fixtures import paired_score
from proposer_arc_raven_math_visual_reward.verl_client import Sampling
from verl import DataProto


def write_training_index(output, step=0):
    groups = []
    for role in ("planner", "coder"):
        members = []
        for i in range(2):
            trajectory = {"text": str(i), "prompt_ids": [1, 2], "response_ids": [10 + i],
                          "response_mask": [1], "rollout_log_probs": [-0.2],
                          "stop_reason": "completed", "source_global_step": step}
            cache = save_trajectory(output, f"{role}_{i}", [{"role": "user", "content": role}],
                                    Sampling(0.7, 8, 1.0), trajectory, step)
            members.append({**cache, "reward": float(i)})
        groups.append({"role": role, "uid": role, "samples": members})
    path = output / "proposer_train.json"
    _write_json(path, {"version": 1, "source_step": step, "groups": groups})
    checksum = file_digest(path)
    _write_json(output / "ready.json", {"proposer": {"proposer_sha256": checksum}})
    return path, checksum


class ProposerRewardTest(unittest.TestCase):
    def test_outcomes_use_exact_counts_and_do_not_penalize_missing_evaluation(self):
        row = {"status": "ok", "candidate_id": "a"}
        self.assertEqual(candidate_reward({**row, "status": "parse_error"}, {}, {}), -1)
        self.assertEqual(candidate_reward(row, {"a": {"error": "ValueError: invalid grid"}}, {}), -1)
        for stage, expected in (
            ("static", -.9), ("python", -.85), ("dsl", -.8), ("determinism", -.75),
            ("contract", -.7), ("family", -.7), ("generator", -.65),
            ("answer", -.6), ("diversity", -.55),
        ):
            with self.subTest(validation_stage=stage):
                rejected = {"a": {"error": "invalid", "validation_stage": stage}}
                self.assertEqual(candidate_reward(row, rejected, {}), expected)
        for stage in ("timeout", "infrastructure"):
            with self.subTest(validation_stage=stage):
                rejected = {"a": {"error": "unavailable", "validation_stage": stage}}
                self.assertIsNone(candidate_reward(row, rejected, {}))
        for k, expected in [(0, -.5), (1, .875), (2, .75), (4, .5), (6, .25), (7, .125), (8, -.5)]:
            score = {"status": "ok", "samples": 8, "successes": k, "mixed_reward": 1}
            with self.subTest(successes=k):
                self.assertEqual(candidate_reward(row, {}, {"a": score}, task="iraven_mesh"), expected)
        for key in ("program_hash", "structural_hash", "behavior_hash", "task_hash", "task_fingerprint"):
            with self.subTest(duplicate=key):
                self.assertEqual(
                    candidate_reward(row, {"a": {"error": f"duplicate_{key}"}}, {"a": score}),
                    REJECTION_REWARDS["duplicate"],
                )
        self.assertEqual(
            candidate_reward(
                row,
                {"a": {"error": "collision", "validation_stage": "duplicate"}},
                {"a": score},
            ),
            REJECTION_REWARDS["duplicate"],
        )
        self.assertIsNone(candidate_reward({**row, "status": "generation_error"}, {}, {}))
        for score in ({}, {"a": {"status": "timeout"}}, {"a": {"status": "partial"}}):
            self.assertIsNone(candidate_reward(row, {}, score))

    def test_cached_dependency_reward_does_not_override_exact_difficulty(self):
        row = {"status": "ok", "candidate_id": "a"}
        for k, expected in [(0, -.5), (1, .875), (4, .5), (7, .125), (8, -.5)]:
            for legacy_reward in (None, 0., .25, 1.):
                with self.subTest(successes=k, legacy_reward=legacy_reward):
                    score = {"status": "ok", "samples": 8, "successes": k,
                             "proposer_reward": legacy_reward}
                    self.assertEqual(candidate_reward(row, {}, {"a": score}, task="iraven_mesh"), expected)

    def test_export_includes_failures_and_averages_all_children_before_frontier_filter(self):
        for excluded in ("missing", "timeout"):
            with self.subTest(excluded=excluded), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                args = SimpleNamespace(output_dir=output, source_global_step=0, programs_per_plan=2, plans_per_group=2, task_type="iraven_mesh")
                def row(**kwargs):
                    return {"trajectory_file": "cache", "trajectory_sha256": "hash", **kwargs}
                plans = [row(plan_id=i, status="ok" if i % 2 == 0 else "parse_error") for i in range(4)]
                candidates = [row(plan_id=0, candidate_id="a", status="ok"),
                              row(plan_id=0, candidate_id="b", status="parse_error"),
                              row(plan_id=2, candidate_id="c", status="ok"),
                              row(plan_id=2, candidate_id="d", status="ok")]
                scores = [{"candidate_id": key, "status": "ok", "samples": 8, "successes": 8}
                          for key in ("a", "c")]
                if excluded != "missing":
                    scores.append({"candidate_id": "d", "status": "timeout" if excluded == "timeout" else "ok",
                                   "samples": 8, "successes": 4})
                _write_jsonl(output / "plans.jsonl", plans)
                _write_jsonl(output / "raw_candidates.jsonl", candidates)
                _write_jsonl(output / "difficulty.jsonl", scores)
                result = export_groups(args)
                groups = json.loads((output / "proposer_train.json").read_text())["groups"]
                self.assertEqual(result["proposer_groups"], {"planner": 1, "coder": 1})
                self.assertEqual({g["role"]: [s["reward"] for s in g["samples"]] for g in groups},
                                 {"coder": [-.5, -1.], "planner": [-.75, -1.]})

    def test_duplicate_reward_keeps_complete_groups_and_penalizes_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = SimpleNamespace(
                output_dir=output,
                source_global_step=0,
                programs_per_plan=2,
                plans_per_group=2,
                task_type="iraven_mesh",
            )

            def row(**kwargs):
                return {"trajectory_file": "cache", "trajectory_sha256": "hash", **kwargs}

            plans = [row(plan_id=i, status="ok" if i % 2 == 0 else "parse_error") for i in range(4)]
            candidates = [
                row(plan_id=0, candidate_id="a", status="ok"),
                row(plan_id=0, candidate_id="b", status="parse_error"),
                row(plan_id=2, candidate_id="c", status="ok"),
                row(plan_id=2, candidate_id="d", status="ok"),
            ]
            _write_jsonl(output / "plans.jsonl", plans)
            _write_jsonl(output / "raw_candidates.jsonl", candidates)
            _write_jsonl(output / "rejected_candidates.jsonl", [{
                "candidate_id": "d",
                "validation_stage": "duplicate",
                "error": "duplicate_program_hash",
            }])
            _write_jsonl(output / "difficulty.jsonl", [
                {"candidate_id": key, "status": "ok", "samples": 8, "successes": 8}
                for key in ("a", "c")
            ])

            result = export_groups(args)
            groups = {
                group["uid"]: [sample["reward"] for sample in group["samples"]]
                for group in json.loads((output / "proposer_train.json").read_text())["groups"]
            }
            self.assertEqual(result["proposer_groups"], {"planner": 2, "coder": 2})
            self.assertEqual(groups["iraven_mesh:coder:0"], [-.5, -1.])
            self.assertEqual(groups["iraven_mesh:coder:2"], [-.5, REJECTION_REWARDS["duplicate"]])
            self.assertEqual(groups["iraven_mesh:planner:0"], [-.75, -1.])
            self.assertEqual(groups["iraven_mesh:planner:1"], [-.625, -1.])

    def test_dynamath_semantic_choice_diversity_shapes_coder_and_planner_rewards(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = SimpleNamespace(
                output_dir=output,
                source_global_step=0,
                programs_per_plan=4,
                plans_per_group=2,
                task_type="dynamath",
            )

            def row(**kwargs):
                return {"trajectory_file": "cache", "trajectory_sha256": "hash", **kwargs}

            plans = [row(plan_id=plan_id, status="ok") for plan_id in range(2)]
            diverse = [
                {"rule": 0, "multiplier": 0, "offset": 0},
                {"rule": 0, "multiplier": 0, "offset": 1},
                {"rule": 0, "multiplier": 1, "offset": 2},
                {"rule": 1, "multiplier": 2, "offset": 3},
            ]
            collapsed = [{"rule": 0, "multiplier": 0, "offset": 0}] * 4
            candidates = []
            verified = []
            audited = []
            scores = []
            for plan_id, ranks_group in enumerate((diverse, collapsed)):
                for variant, ranks in enumerate(ranks_group):
                    candidate_id = f"cand_{plan_id}_{variant}"
                    candidates.append(row(
                        plan_id=plan_id,
                        candidate_id=candidate_id,
                        status="ok",
                    ))
                    verified.append({
                        "candidate_id": candidate_id,
                        **({} if candidate_id == "cand_0_3" else {"choice_ranks": ranks}),
                    })
                    if candidate_id == "cand_0_3":
                        audited.append({"candidate_id": candidate_id, "choice_ranks": ranks})
                    scores.append({
                        "candidate_id": candidate_id,
                        "status": "ok",
                        "samples": 8,
                        "successes": 4,
                    })
            _write_jsonl(output / "plans.jsonl", plans)
            _write_jsonl(output / "raw_candidates.jsonl", candidates)
            _write_jsonl(output / "verified_tasks.jsonl", verified)
            _write_jsonl(output / "freedom_contract_audit.jsonl", audited)
            _write_jsonl(output / "difficulty.jsonl", scores)

            export_groups(args)
            groups = {
                group["uid"]: group["samples"]
                for group in json.loads((output / "proposer_train.json").read_text())["groups"]
            }
            diverse_scores = [13 / 27, 13 / 27, 19 / 27, 1.0]
            for sample, expected_score, ranks in zip(
                groups["dynamath:coder:0"], diverse_scores, diverse, strict=True
            ):
                self.assertEqual(sample["base_reward"], .5)
                self.assertEqual(sample["choice_ranks"], ranks)
                self.assertAlmostEqual(sample["semantic_diversity_score"], expected_score)
                self.assertAlmostEqual(
                    sample["semantic_diversity_reward"],
                    DYNAMATH_SEMANTIC_DIVERSITY_WEIGHT * expected_score,
                )
                self.assertAlmostEqual(
                    sample["reward"],
                    .5 + DYNAMATH_SEMANTIC_DIVERSITY_WEIGHT * expected_score,
                )
            self.assertTrue(all(
                sample["semantic_diversity_score"] == 0
                and sample["semantic_diversity_reward"] == 0
                and sample["reward"] == .5
                for sample in groups["dynamath:coder:1"]
            ))
            planner_rewards = [
                sample["reward"] for sample in groups["dynamath:planner:0"]
            ]
            self.assertAlmostEqual(planner_rewards[0], .7)
            self.assertAlmostEqual(planner_rewards[1], .5)

    def test_selection_preserves_groups_and_rejects_stale_or_changed_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, checksum = write_training_index(Path(tmp))
            selected = select_samples(path, checksum, 0, 8, 7)
            self.assertEqual(selected, select_samples(path, checksum, 0, 8, 7))
            self.assertEqual([s["role"] for s in selected], ["planner"] * 2 + ["coder"] * 2)
            with self.assertRaisesRegex(ValueError, "policy step"):
                select_samples(path, checksum, 1, 8, 7)
            load_trajectory.cache_clear()
            Path(selected[0]["trajectory_file"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                select_samples(path, checksum, 0, 8, 7)
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "index changed"):
                select_samples(path, checksum, 0, 8, 7)

    def test_config_rejects_invalid_sampling_and_group_budgets(self):
        for kwargs in ({"proposer_batch_size": 3}, {"planner_weight": float("nan")},
                       {"pipeline": {"plans_per_group": 1}}, {"pipeline": {"top_p": .95}},
                       {"pipeline": {"coder_temperature": 0}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate()


class GroupedGenerationTest(unittest.IsolatedAsyncioTestCase):
    async def test_partial_coder_append_resumes_with_stable_variant_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = build_parser().parse_args(["all", "--output-dir", tmp, "--num-candidates", "8",
                                              "--programs-per-plan", "4", "--plans-per-group", "2"])
            args.train_proposer, args.source_global_step = True, 0
            client = FakeClient()
            client.complete_with_trajectories = AsyncMock(wraps=client.complete_with_trajectories)
            await generate(args, client)
            rows = list(_record_map(output / "raw_candidates.jsonl", "candidate_id").values())
            _write_jsonl(output / "raw_candidates.jsonl", [r for r in rows if r["plan_id"] == 0 or r["variant"] < 2])
            await generate(args, client)
            call = client.complete_with_trajectories.call_args
            self.assertEqual(call.kwargs["seed"], args.seed + 1_000_000 + 1 + 2)
            self.assertEqual(call.args[1].n, 2)
            _write_jsonl(output / "difficulty.jsonl", [
                paired_score(k_v=r["variant"], candidate_id=r["candidate_id"])
                for r in rows
            ])
            info = export_groups(args)
            samples = select_samples(output / "proposer_train.json", info["proposer_sha256"], 0, 16, 1)
            self.assertEqual(sum(s["role"] == "coder" for s in samples), 8)

    async def test_same_prompt_groups_keep_malformed_samples_across_resume(self):
        class Client(FakeClient):
            def __init__(self):
                super().__init__()
                self.calls = []

            async def complete_with_trajectories(self, messages, sampling, seed=None, enable_thinking=None):
                self.calls.append((copy.deepcopy(messages), seed, sampling.n))
                outputs = await super().complete_with_trajectories(messages, sampling, seed, enable_thinking)
                if "design" in messages[0]["content"] and len(self.calls) == 1:
                    outputs[0]["text"] = "invalid JSON"
                return outputs

        with tempfile.TemporaryDirectory() as tmp:
            args = build_parser().parse_args(["all", "--output-dir", tmp, "--num-candidates", "4",
                                              "--programs-per-plan", "2", "--plans-per-group", "2"])
            args.train_proposer, args.source_global_step = True, 0
            client = Client()
            await generate(args, client)
            planner_calls = [c for c in client.calls if "design" in c[0][0]["content"]]
            self.assertEqual(planner_calls[0][0], planner_calls[1][0])
            self.assertNotEqual(planner_calls[0][1], planner_calls[1][1])
            plans = _record_map(Path(tmp) / "plans.jsonl", "plan_id")
            self.assertEqual(plans[0]["status"], "parse_error")
            self.assertTrue(Path(plans[0]["trajectory_file"]).exists())
            count = len(client.calls)
            await generate(args, client)
            self.assertEqual(len(client.calls), count)


class JointBatchTest(unittest.TestCase):
    def test_optimizer_schedule_counts_both_updates(self):
        from proposer_arc_raven_math_visual_reward.trainer import ArcTrainer

        trainer = object.__new__(ArcTrainer)
        trainer.config = SimpleNamespace(
            arc=OmegaConf.structured(Config(rounds=3, train_steps=8)),
            data=SimpleNamespace(train_batch_size=64),
            actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(
                ppo_mini_batch_size=32, optim=SimpleNamespace(total_training_steps=-1))),
        )
        trainer._create_dataloader(None, [0], list, None)
        self.assertEqual(trainer.total_training_steps, 24)
        self.assertEqual(trainer.config.actor_rollout_ref.actor.optim.total_training_steps, 27)

    def test_role_weighting_after_grpo_and_padding_have_no_policy_gradient(self):
        from verl.trainer.ppo.core_algos import agg_loss, compute_grpo_outcome_advantage

        def batch(n):
            return DataProto.from_dict(
                tensors={"response_mask": torch.ones(n, 2), "rm_scores": torch.zeros(n, 2)},
                non_tensors={"multi_modal_inputs": np.array([{} for _ in range(n)], dtype=object)},
            )
        for mode in ("token-mean", "seq-mean-token-mean"):
            solver, proposer = batch(2), batch(4)
            solver.meta_info["temperature"] = 1.0
            solver.non_tensor_batch["uid"] = np.array(["solver"] * 2, dtype=object)
            solver.batch["rm_scores"][:, -1] = torch.tensor([0., 1.])
            proposer.batch["rm_scores"][:, -1] = torch.tensor([-1., -.5, -.5, .875])
            samples = [{"uid": role, "role": role, "temperature": .7}
                       for role in ("planner", "planner", "coder", "coder")]
            joint = merge_batches(solver, proposer, samples, 8)
            self.assertEqual(len(joint), 10)
            self.assertEqual(proposer.batch["response_mask"].sum().item(), 8)
            self.assertEqual(joint.batch["response_mask"][-4:].sum().item(), 0)
            self.assertEqual(joint.batch["rm_scores"][-4:].sum().item(), 0)
            self.assertNotIn("temperature", joint.meta_info)
            self.assertTrue(torch.allclose(joint.to_tensordict()["temperature"], torch.tensor([1., 1.] + [.7] * 8)))
            advantages, _ = compute_grpo_outcome_advantage(
                joint.batch["rm_scores"], joint.batch["response_mask"], joint.non_tensor_batch["uid"])
            self.assertTrue(torch.all(advantages[:6:2] < 0))
            self.assertTrue(torch.all(advantages[1:6:2] > 0))
            joint.batch["advantages"] = advantages
            solver_advantages = advantages[:2].clone()
            weight_proposer_advantages(joint, 1., 2., mode)
            log_ratio = torch.zeros_like(advantages, requires_grad=True)
            loss = agg_loss(-log_ratio * joint.batch["advantages"], joint.batch["response_mask"], mode,
                            global_batch_size=len(joint) if mode != "token-mean" else None)
            loss.backward()
            self.assertEqual(log_ratio.grad[-4:].abs().sum().item(), 0)
            self.assertTrue(torch.equal(joint.batch["advantages"][:2], solver_advantages))
            # GRPO's std + epsilon makes ratios approximate across different reward scales.
            self.assertAlmostEqual(log_ratio.grad[4:6].abs().sum().item()
                                   / log_ratio.grad[2:4].abs().sum().item(), 2., delta=1e-5)

    def test_actor_updates_proposer_before_solver(self):
        from proposer_arc_raven_math_visual_reward.trainer import ArcTrainer
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer

        batch = DataProto.from_dict(
            tensors={"response_mask": torch.ones(6, 1), "advantages": torch.ones(6, 1)},
            non_tensors={"arc_role": np.array(
                ["solver", "solver", "planner", "coder", "padding", "padding"], dtype=object
            )},
        )
        trainer = object.__new__(ArcTrainer)
        trainer.arc = Config()
        trainer.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(loss_agg_mode="token-mean")
        ))
        order = []

        def update(_, part):
            order.append(set(part.non_tensor_batch["arc_role"]))
            return DataProto.from_dict(tensors={}, meta_info={"metrics": {"loss": len(part)}})

        with patch.object(RayPPOTrainer, "_update_actor", new=update):
            output = trainer._update_actor(batch)
        self.assertEqual(order, [{"planner", "coder", "padding"}, {"solver"}])
        self.assertTrue(torch.equal(batch.batch["advantages"][:2], torch.ones(2, 1)))
        self.assertEqual(output.meta_info["metrics"], {"loss": 2, "proposer/loss": 4})


class CachedProposerTest(unittest.IsolatedAsyncioTestCase):
    async def test_cached_tokens_reward_and_length_checks_without_inference(self):
        from proposer_arc_raven_math_visual_reward.cached_agent_loop import ArcCachedProposerAgentLoop

        with tempfile.TemporaryDirectory() as tmp:
            path, checksum = write_training_index(Path(tmp))
            sample = select_samples(path, checksum, 0, 8, 1)[1]
            agent = object.__new__(ArcCachedProposerAgentLoop)
            agent.data_config = SimpleNamespace(max_prompt_length=8, max_response_length=8)
            agent.server_manager = SimpleNamespace(generate=AsyncMock(side_effect=AssertionError("no inference")))
            output = await agent.run({}, extra_info=sample)
            self.assertEqual(output.response_ids, [11])
            self.assertEqual(output.reward_score, 1.)
            output = await agent.run({}, extra_info={**sample, "reward": -1.})
            self.assertEqual(output.reward_score, -1.)
            agent.server_manager.generate.assert_not_awaited()
            with self.assertRaisesRegex(ValueError, "policy step"):
                await agent.run({}, extra_info={**sample, "source_step": 1})
            agent.data_config.max_prompt_length = 1
            with self.assertRaisesRegex(ValueError, "sequence limits"):
                await agent.run({}, extra_info=sample)

    async def test_cached_solver_selects_exact_sample_without_inference(self):
        from proposer_arc_raven_math_visual_reward.cached_agent_loop import ArcCachedSolverAgentLoop

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "solver.json.gz"
            _write_json_gz(path, {
                "version": 1, "task_id": "task", "source_global_step": 3,
                "prompt_ids": [1, 2], "responses": [
                    {"response_ids": [10 + i], "response_mask": [1],
                     "rollout_log_probs": [-.1 - i], "stop_reason": "completed"}
                    for i in range(2)
                ],
            })
            checksum = file_digest(path)
            extra = {"task_id": "task", "rollout_source_step": 3, "solver_samples": 2,
                     "rollout_cache_path": str(path), "rollout_cache_sha256": checksum,
                     "response_index": 1}
            agent = object.__new__(ArcCachedSolverAgentLoop)
            agent.data_config = SimpleNamespace(max_prompt_length=8, max_response_length=8)
            agent.process_multi_modal_info = AsyncMock(return_value={})
            agent._get_mm_processor_kwargs = lambda audios: {}
            agent.apply_chat_template = AsyncMock(return_value=[1, 2])
            agent.server_manager = SimpleNamespace(generate=AsyncMock(side_effect=AssertionError("no inference")))
            output = await agent.run({}, extra_info=extra, raw_prompt=[])
            self.assertEqual(output.response_ids, [11])
            self.assertEqual(output.response_logprobs, [-1.1])
            self.assertEqual(output.extra_fields["min_global_steps"], 3)
            agent.server_manager.generate.assert_not_awaited()
            load_solver_trajectory.cache_clear()
            with self.assertRaisesRegex(ValueError, "provenance"):
                await agent.run({}, extra_info={**extra, "rollout_source_step": 2}, raw_prompt=[])

    async def test_real_qwen_postprocessing_and_actor_preserve_mixed_temperatures(self):
        from unittest.mock import MagicMock

        from proposer_arc_raven_math_visual_reward.evolve import DEFAULT_MODEL
        from proposer_arc_raven_math_visual_reward.tests.test_verl_integration import training_config
        from proposer_arc_raven_math_visual_reward.trainer import ArcTrainer
        from proposer_arc_raven_math_visual_reward.verl_client import VerlClient, solver_messages
        from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
        from verl.utils import hf_processor

        if not Path(DEFAULT_MODEL).exists():
            self.skipTest("local Qwen processor not installed")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        config = training_config()
        config.data.max_prompt_length, config.data.max_response_length = 4096, 8
        processor = hf_processor(DEFAULT_MODEL, local_files_only=True, trust_remote_code=True)
        self.assertIsNotNone(processor)
        self.assertTrue(hasattr(processor, "get_rope_index"))
        client = VerlClient(None, processor.tokenizer, processor, config.data)
        task = {"train": [{"input": [[0]], "output": [[1]]}] * 3,
                "test": [{"input": [[0]], "output": [[1]]}]}
        messages = solver_messages(task)
        request = await client.prepare(messages)
        worker = object.__new__(AgentLoopWorker)
        worker.config, worker.rollout_config = config, config.actor_rollout_ref.rollout
        worker.tokenizer, worker.processor = processor.tokenizer, processor
        worker.mm_processor_kwargs = dict(config.data.mm_processor_kwargs)
        worker.reward_loop_worker_handles = []
        worker._compute_teacher_logprobs = AsyncMock()
        solver_output = AgentLoopOutput(
            prompt_ids=request["prompt_ids"], response_ids=[10, 11], response_mask=[1, 1],
            response_logprobs=[-.1, -.2], num_turns=2, metrics=AgentLoopMetrics(), reward_score=1.,
            multi_modal_data={"images": request["image_data"]}, mm_processor_kwargs=request["mm_processor_kwargs"],
        )
        solver = worker._postprocess([await worker._agent_loop_postprocess(solver_output, False, raw_prompt=messages)])
        text_request = await client.prepare([{"role": "user", "content": "Design a grid task."}], False)
        proposer_output = AgentLoopOutput(
            prompt_ids=text_request["prompt_ids"], response_ids=[12], response_mask=[1],
            response_logprobs=[-.3], num_turns=2, metrics=AgentLoopMetrics(), reward_score=.75,
        )
        proposer = worker._postprocess([await worker._agent_loop_postprocess(proposer_output, False, raw_prompt=[])])
        solver.meta_info["temperature"] = 1.
        solver.non_tensor_batch["uid"] = np.array(["solver"], dtype=object)
        self.assertEqual(solver.batch["position_ids"].shape[1], 4)
        self.assertEqual(proposer.batch["position_ids"].shape[1], 4)
        joint = merge_batches(solver, proposer, [{"role": "coder", "uid": "coder", "temperature": .7}], 2)
        self.assertIn("pixel_values", joint.non_tensor_batch["multi_modal_inputs"][0])
        self.assertEqual(joint.non_tensor_batch["multi_modal_inputs"][1], {})
        self.assertEqual(joint.batch["rm_scores"][1].sum().item(), .75)
        joint.batch["advantages"] = torch.ones_like(joint.batch["response_mask"], dtype=torch.float32)
        trainer = object.__new__(ArcTrainer)
        trainer.config, trainer.arc = config, Config()
        from verl.utils import tensordict_utils as tu

        trainer.actor_rollout_wg = SimpleNamespace(
            update_actor=MagicMock(return_value=tu.get_tensordict({}, {"metrics": {"mfu": 0.}}))
        )
        trainer._update_actor(joint)
        self.assertEqual(trainer.actor_rollout_wg.update_actor.call_count, 2)
        proposer_sent = trainer.actor_rollout_wg.update_actor.call_args_list[0].args[0]
        solver_sent = trainer.actor_rollout_wg.update_actor.call_args_list[1].args[0]
        self.assertTrue(torch.allclose(proposer_sent["temperature"], torch.tensor([.7, .7])))
        self.assertTrue(torch.allclose(solver_sent["temperature"], torch.tensor([1.])))
