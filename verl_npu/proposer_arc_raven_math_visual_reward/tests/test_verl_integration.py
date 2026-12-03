"""CPU contract tests against the actual verl trainer and agent interfaces."""
from __future__ import annotations

import asyncio
import copy
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from omegaconf import OmegaConf
from PIL import Image

from proposer_arc_raven_math_visual_reward.evolve import Config, DEFAULT_MODEL, ROOT
from proposer_arc_raven_math_visual_reward.main_ppo import configure, record_experiment
from proposer_arc_raven_math_visual_reward.rounds import RoundDataLoader
from proposer_arc_raven_math_visual_reward.verl_client import Sampling, VerlClient, solver_messages


def training_config():
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_megatron_trainer", overrides=[
            "actor_rollout_ref.rollout.name=vllm", "actor_rollout_ref.rollout.mode=async",
            "actor_rollout_ref.rollout.top_k=-1", "algorithm.adv_estimator=grpo",
            "data.max_prompt_length=16384", "data.max_response_length=49152",
            "data.train_batch_size=64",
            "actor_rollout_ref.rollout.n=8",
            "actor_rollout_ref.actor.ppo_mini_batch_size=32",
            "data.filter_overlong_prompts=True",
            "+data.apply_chat_template_kwargs.enable_thinking=True",
            "+data.mm_processor_kwargs.min_pixels=50176", "+data.mm_processor_kwargs.max_pixels=180000",
        ])
    configure(config, Config())
    return config


class ContractTest(unittest.TestCase):
    def test_initialization_retry_archives_protocol_but_preserves_training_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            before, after = {"filter_workers": 1}, {"filter_workers": None}
            record_experiment(output, before)
            record_experiment(output, after)
            archive = next((output / "startup_protocols").glob("*.json"))
            self.assertEqual(json.loads(archive.read_text()), before)
            self.assertEqual(json.loads((output / "experiment.json").read_text()), after)
            for directory in ("round_001", "checkpoints", "validation"):
                with self.subTest(directory=directory):
                    (output / directory).mkdir()
                    with self.assertRaisesRegex(ValueError, "changed after startup"):
                        record_experiment(output, before)
                    (output / directory).rmdir()

    def test_api_concurrency_can_change_after_training_state_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            before = {
                "settings": {"arc": {"pipeline": {"api_concurrency": 64, "solver_samples": 8}}},
                "code_sha256": {"proposer/main_ppo.py": "same"},
            }
            after = copy.deepcopy(before)
            after["settings"]["arc"]["pipeline"]["api_concurrency"] = 192
            record_experiment(output, before)
            (output / "round_001").mkdir()

            record_experiment(output, after)

            archive = next((output / "startup_protocols").glob("*.json"))
            self.assertEqual(json.loads(archive.read_text()), before)
            self.assertEqual(json.loads((output / "experiment.json").read_text()), after)

    def test_semantic_pipeline_change_is_rejected_after_training_state_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            before = {
                "settings": {"arc": {"pipeline": {"api_concurrency": 64, "solver_samples": 8}}},
                "code_sha256": {"proposer/main_ppo.py": "same"},
            }
            after = copy.deepcopy(before)
            after["settings"]["arc"]["pipeline"]["solver_samples"] = 4
            record_experiment(output, before)
            (output / "round_001").mkdir()

            with self.assertRaisesRegex(ValueError, "changed after startup"):
                record_experiment(output, after)

    def test_single_job_config_and_incompatible_overrides(self):
        config = training_config()
        self.assertFalse(config.trainer.use_v1)
        self.assertEqual(config.trainer.total_training_steps, 12)
        self.assertEqual(config.trainer.total_epochs, 1)
        self.assertEqual(config.data.train_files, [])
        self.assertEqual(config.data.image_patch_size, 16)
        self.assertIsNone(config.data.filter_overlong_prompts_workers)
        self.assertFalse(config.actor_rollout_ref.actor.checkpoint.async_save)
        self.assertEqual(config.actor_rollout_ref.rollout.val_kwargs.n, 1)
        config.actor_rollout_ref.rollout.top_k = 20
        with self.assertRaisesRegex(ValueError, "top_k"):
            configure(config, Config())

    def test_length_filter_does_not_fork_after_processor_warmup(self):
        import datasets
        import torch

        from verl.utils.dataset.rl_dataset import RLHFDataset

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                return "text"

            def tokenizer(self, text, **kwargs):
                return {"input_ids": [1, 2]}

        config = training_config()
        config.data.filter_overlong_prompts_workers = 1
        configure(config, Config())
        # Exercise Dataset.filter with warmed Torch pools and the recipe's
        # actual setting. Fail immediately if datasets tries to create a pool.
        torch.mm(torch.ones(64, 64), torch.ones(64, 64))
        dataset = RLHFDataset.__new__(RLHFDataset)
        dataset.__dict__.update(
            processor=Processor(), tokenizer=None, prompt_key="prompt",
            image_key="images", video_key="videos", audio_key="audios",
            image_patch_size=16, config=config.data, apply_chat_template_kwargs={},
            tool_schemas=None, mm_processor_kwargs={}, max_prompt_length=10,
            filter_overlong_prompts=True, num_workers=config.data.filter_overlong_prompts_workers,
        )
        frame = datasets.Dataset.from_list([{"prompt": [{"role": "user", "content": "test"}]}])
        with patch("datasets.arrow_dataset.mp.Pool", side_effect=AssertionError("filter must not fork")):
            self.assertEqual(len(dataset.maybe_filter_out_long_prompts(frame)), 1)

    def test_checkpoint_cursor_matches_ppo_step(self):
        from proposer_arc_raven_math_visual_reward.trainer import ArcTrainer
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer

        with tempfile.TemporaryDirectory() as tmp:
            trainer = object.__new__(ArcTrainer)
            trainer.arc = Config(output_dir=tmp, rounds=2, train_steps=3, min_accepted=1)
            trainer.global_steps = 2
            trainer.total_training_steps = 6
            trainer.train_dataloader = RoundDataLoader(trainer.arc, 1, None, None, None)
            trainer.train_dataloader.completed = 2
            with patch.object(RayPPOTrainer, "_load_checkpoint"):
                trainer._load_checkpoint()
                trainer.train_dataloader.completed = 1
                with self.assertRaisesRegex(ValueError, "matching ARC dataloader"):
                    trainer._load_checkpoint()

    def test_round_runs_only_with_matching_weights_and_drains_requests(self):
        from proposer_arc_raven_math_visual_reward.trainer import ArcTrainer
        from proposer_arc_raven_math_visual_reward.pipeline import _write_json

        with tempfile.TemporaryDirectory() as tmp:
            trainer = object.__new__(ArcTrainer)
            trainer.arc = Config(output_dir=tmp, rounds=2, train_steps=3)
            trainer.config = training_config()
            trainer.tokenizer = trainer.processor = None
            trainer.llm_server_manager = MagicMock()
            trainer.checkpoint_manager = SimpleNamespace(
                abort_replicas=AsyncMock(), resume_generation_replicas=AsyncMock())
            trainer.global_steps = 5
            with self.assertRaisesRegex(ValueError, "different policy"):
                trainer._prepare_round(2)
            trainer.global_steps = 4
            with patch("proposer_arc_raven_math_visual_reward.trainer.prepare_round", new=AsyncMock(return_value=Path(tmp))) as prepare:
                self.assertEqual(trainer._prepare_round(2), Path(tmp))
                prepare.assert_awaited_once()
            trainer.checkpoint_manager.abort_replicas.assert_awaited_once()
            trainer.checkpoint_manager.resume_generation_replicas.assert_awaited_once()
            with patch("proposer_arc_raven_math_visual_reward.trainer.prepare_round", new=AsyncMock(side_effect=RuntimeError("failed"))):
                with self.assertRaises(RuntimeError):
                    trainer._prepare_round(2)
            self.assertEqual(trainer.checkpoint_manager.abort_replicas.await_count, 2)


class RolloutClientTest(unittest.IsolatedAsyncioTestCase):
    async def test_prepare_detaches_lazy_images_before_worker_threads(self):
        encoded = BytesIO()
        Image.new("RGB", (2, 2), (12, 34, 56)).save(encoded, format="PNG")
        source = Image.open(BytesIO(encoded.getvalue()))
        messages = [{"role": "user", "content": [{"type": "image", "image": source}]}]
        client = VerlClient(None, None, None, None)

        def inspect(prepared_messages, enable_thinking):
            image = prepared_messages[0]["content"][0]["image"]
            return image, enable_thinking, image.tobytes()

        client._prepare = inspect
        prepared = await asyncio.gather(*(client.prepare(messages, False) for _ in range(8)))

        images = [result[0] for result in prepared]
        self.assertEqual(len({id(image) for image in images}), 8)
        self.assertTrue(all(image is not source and getattr(image, "fp", None) is None for image in images))
        self.assertTrue(all(result[1] is False for result in prepared))
        self.assertEqual({result[2] for result in prepared}, {bytes((12, 34, 56)) * 4})

    async def test_timed_out_remote_request_is_aborted(self):
        from verl.workers.rollout.llm_server import LLMServerClient

        config = training_config()
        client = LLMServerClient(config)
        captured = {}

        async def slow(**kwargs):
            captured.update(kwargs)
            await asyncio.sleep(10)

        server = SimpleNamespace(generate=SimpleNamespace(remote=slow),
                                 abort_request=SimpleNamespace(remote=AsyncMock()))
        client._acquire_server = AsyncMock(return_value=("server", server))
        client._release_server = MagicMock()
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(client.generate("session", prompt_ids=[1], sampling_params={}), timeout=.02)
        server.abort_request.remote.assert_awaited_once_with(
            request_id=captured["request_id"], reset_prefix_cache=False)
        client._release_server.assert_called_once_with("server")

    @unittest.skipUnless(Path(DEFAULT_MODEL).exists(), "local Qwen3.5 processor not installed")
    async def test_actual_training_agent_and_trial_input_are_identical(self):
        from transformers import AutoProcessor
        from verl.experimental.agent_loop.agent_loop import DictConfigWrap
        from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
        from verl.utils.dataset.rl_dataset import RLHFDataset

        config = training_config()
        processor = AutoProcessor.from_pretrained(DEFAULT_MODEL, local_files_only=True, trust_remote_code=True)
        tokenizer = processor.tokenizer
        server = SimpleNamespace(generate=AsyncMock(return_value=SimpleNamespace(
            token_ids=tokenizer.encode("result", add_special_tokens=False),
            log_probs=None, num_preempted=0, routed_experts=None, extra_fields={}, stop_reason="completed")))
        task = {"train": [{"input": [[0, 1]], "output": [[1, 0]]}] * 3,
                "test": [{"input": [[0, 2]], "output": [[2, 0]]}]}
        client = VerlClient(server, tokenizer, processor, config.data)
        messages = solver_messages(task)
        expected = await client.prepare(messages)
        agent = SingleTurnAgentLoop(
            trainer_config=DictConfigWrap(config), server_manager=server, tokenizer=tokenizer,
            processor=processor, dataset_cls=RLHFDataset, data_config=DictConfigWrap(config.data))
        await agent.run({"max_tokens": 10}, raw_prompt=copy.deepcopy(messages))
        actual = server.generate.call_args.kwargs
        self.assertEqual(expected["prompt_ids"], actual["prompt_ids"])
        self.assertEqual(expected["mm_processor_kwargs"], actual["mm_processor_kwargs"])
        self.assertEqual(len(actual["image_data"]), 7)
        for a, b in zip(expected["image_data"], actual["image_data"], strict=True):
            self.assertEqual(a.size, b.size)
            self.assertEqual(a.tobytes(), b.tobytes())
        server.generate.reset_mock()
        self.assertEqual(await client.complete(messages, Sampling(1., 10, 1., n=8), seed=10), ["result"] * 8)
        params = [call.kwargs["sampling_params"] for call in server.generate.call_args_list]
        self.assertEqual(sorted(p["seed"] for p in params), list(range(10, 18)))
        self.assertTrue(all(p["max_tokens"] == 10 and p["top_k"] == -1 for p in params))
        server.generate.return_value.log_probs = [-0.25] * len(tokenizer.encode("result", add_special_tokens=False))
        server.generate.return_value.extra_fields = {"global_steps": 0}
        cached = await client.complete_with_trajectories(messages, Sampling(1., 10, 1., n=1), seed=12)
        self.assertEqual(cached[0]["response_ids"], tokenizer.encode("result", add_special_tokens=False))
        self.assertEqual(cached[0]["response_mask"], [1] * len(cached[0]["response_ids"]))
        self.assertEqual(cached[0]["rollout_log_probs"], [-0.25] * len(cached[0]["response_ids"]))
        self.assertTrue(server.generate.call_args.kwargs["sampling_params"]["logprobs"])
        config.data.max_prompt_length = 1
        with self.assertRaisesRegex(ValueError, "prompt has"):
            await client.prepare(messages)


class PersistentFitTest(unittest.TestCase):
    def test_real_ppo_loop_orders_two_rounds_and_preserves_policy(self):
        from proposer_arc_raven_math_visual_reward.tests.test_proposer_rl import write_training_index
        import numpy as np
        import torch
        from contextlib import ExitStack

        from proposer_arc_raven_math_visual_reward.trainer import ArcTrainer
        from verl.protocol import DataProto
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer
        from verl.utils.dataset.rl_dataset import collate_fn

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            config = training_config()
            config.trainer.balance_batch = False
            config.trainer.test_freq = config.trainer.save_freq = 2
            config.actor_rollout_ref.rollout.n = 2
            config.actor_rollout_ref.rollout.agent.num_workers = 2
            trainer = object.__new__(ArcTrainer)
            trainer.arc = Config(output_dir=tmp, rounds=2, train_steps=2, min_accepted=1, proposer_batch_size=8)
            trainer.config = config
            trainer.total_training_steps = 4
            trainer.train_dataset = []
            trainer.use_rm = trainer.use_critic = False
            trainer.use_reference_policy = True
            trainer.actor_rollout_wg = MagicMock()
            trainer.resource_pool_manager = MagicMock()
            trainer._dump_executor = SimpleNamespace(_shutdown=False)
            events = []
            policy = {"version": 0, "awake": False}

            def sync(step):
                self.assertEqual(step, policy["version"])
                policy["awake"] = True
                events.append(("sync", step))

            def sleep():
                policy["awake"] = False
                events.append(("sleep", policy["version"]))

            trainer.checkpoint_manager = SimpleNamespace(update_weights=sync, sleep_replicas=sleep)

            def prepare(number):
                self.assertTrue(policy["awake"])
                self.assertEqual(policy["version"], (number - 1) * 2)
                events.append(("prepare", number))
                write_training_index(Path(tmp) / f"round_{number:03d}", policy["version"])
                path = Path(tmp) / str(number)
                path.write_text(str(number))
                return path

            rows = [{"dummy_tensor": torch.tensor([i]), "raw_prompt": [],
                     "reward_model": {}, "data_source": "arc", "extra_info": {}} for i in range(4)]
            trainer.train_dataloader = RoundDataLoader(trainer.arc, 2, prepare, lambda p: rows, collate_fn)

            def generate(batch):
                name = batch.non_tensor_batch["agent_name"][0]
                self.assertEqual(policy["awake"], name == "arc_cached_solver")
                events.append((name, policy["version"]))
                if name == "arc_cached_proposer":
                    self.assertTrue(all(s["source_step"] == policy["version"]
                                        for s in batch.non_tensor_batch["extra_info"]))
                else:
                    self.assertEqual([s["response_index"] for s in batch.non_tensor_batch["extra_info"]],
                                     [0, 1, 0, 1])
                n = len(batch)
                return DataProto.from_dict(
                    tensors={"responses": torch.ones(n, 1, dtype=torch.long),
                             "attention_mask": torch.ones(n, 2), "response_mask": torch.ones(n, 1),
                             "rollout_log_probs": torch.zeros(n, 1),
                             "rm_scores": torch.tensor([[0.], [1.]] * (n // 2))},
                    non_tensors={"multi_modal_inputs": np.array([{} for _ in range(n)], dtype=object)},
                    meta_info={"timing": {}})

            trainer.async_rollout_manager = SimpleNamespace(generate_sequences=generate)

            def old_log_prob(batch):
                self.assertFalse(policy["awake"])
                return DataProto.from_dict(tensors={"old_log_probs": torch.zeros(len(batch), 1),
                                                    "entropys": torch.zeros(len(batch), 1)}), 0

            trainer._compute_old_log_prob = old_log_prob
            trainer._compute_ref_log_prob = lambda batch: DataProto.from_dict(
                tensors={"ref_log_prob": torch.zeros(len(batch), 1)})

            def update(batch):
                self.assertFalse(policy["awake"])
                if policy["version"] % 2 == 0:
                    roles = batch.non_tensor_batch["arc_role"].tolist()
                    self.assertEqual({r: roles.count(r) for r in set(roles)},
                                     {"solver": 4, "planner": 2, "coder": 2, "padding": 4})
                    self.assertNotIn("temperature", batch.meta_info)
                    self.assertEqual(batch.batch["advantages"][-4:].sum().item(), 0)
                else:
                    self.assertEqual(len(batch), 4)
                    self.assertNotIn("arc_role", batch.non_tensor_batch)
                policy["version"] += 1
                events.append(("update", policy["version"]))
                return DataProto.from_dict(tensors={}, meta_info={"metrics": {}})

            trainer._update_actor = update
            trainer._load_checkpoint = lambda: None
            trainer._save_checkpoint = lambda: self.assertEqual(
                trainer.train_dataloader.state_dict()["completed"], trainer.global_steps)
            trainer._validate = lambda: {"accuracy": 0.}
            trainer._start_profiling = trainer._stop_profiling = trainer._shutdown_dump_executor = lambda *a: None
            stack.enter_context(patch("verl.utils.tracking.Tracking"))
            for name in ("compute_data_metrics", "compute_timing_metrics", "compute_throughout_metrics",
                         "compute_variance_proxy_metrics", "compute_spec_decode_metrics"):
                stack.enter_context(patch(f"verl.trainer.ppo.ray_trainer.{name}", return_value={}))
            stack.enter_context(patch("verl.trainer.ppo.ray_trainer.should_save_ckpt_esi", return_value=False))
            RayPPOTrainer.fit(trainer)
            self.assertEqual(policy["version"], 4)
            self.assertEqual([e for e in events if e[0] == "prepare"], [("prepare", 1), ("prepare", 2)])
            self.assertLess(events.index(("sync", 2)), events.index(("prepare", 2)))
            self.assertEqual([e[1] for e in events if e[0] == "arc_cached_solver"], [0, 1, 2, 3])
            self.assertEqual([e[1] for e in events if e[0] == "arc_cached_proposer"], [0, 2])

    def test_round_batches_follow_dynamic_without_replacement_stream(self):
        import torch
        from verl.utils.dataset.rl_dataset import collate_fn

        config = Config(rounds=1, train_steps=4, min_accepted=100, seed=31)
        rows = [
            {"dummy_tensor": torch.tensor([index]), "extra_info": {"task_id": f"t{index}"}}
            for index in range(300)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "round.parquet"
            source.write_text("stable")
            loader = RoundDataLoader(config, 64, lambda number: source, lambda path: rows, collate_fn)
            batches = list(loader)
        selected = [value for batch in batches for value in batch["dummy_tensor"].squeeze(-1).tolist()]
        self.assertEqual(len(batches), 4)
        self.assertEqual(len(selected), 256)
        self.assertEqual(len(set(selected)), 256)
        self.assertTrue(all(name == "arc_cached_solver" for batch in batches for name in batch["agent_name"]))

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "round.parquet"
            source.write_text("stable")
            loader = RoundDataLoader(config, 64, lambda number: source, lambda path: rows[:255], collate_fn)
            with self.assertRaisesRegex(ValueError, "256 unique tasks"):
                list(loader)
