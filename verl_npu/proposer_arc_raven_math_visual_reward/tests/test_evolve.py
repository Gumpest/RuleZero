from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from proposer_arc_raven_math_visual_reward.evolve import Config, fixed_validation, load_config
from proposer_arc_raven_math_visual_reward.mathvista import MATHVISTA_BENCHMARK
from proposer_arc_raven_math_visual_reward.pipeline import _parquet_schema
from proposer_arc_raven_math_visual_reward.preflight import check_hf_checkpoint, check_parquet
from proposer_arc_raven_math_visual_reward.rounds import (
    RoundDataLoader,
    _merge_training_parquet,
    _smallest_normalized_targets,
    prepare_round,
)
from proposer_arc_raven_math_visual_reward.tests.test_pipeline import FakeClient


def write_data(path, rows=1):
    row = {"data_source": "arc", "prompt": [], "images": [], "ability": "arc",
           "reward_model": {"style": "rule", "ground_truth": '[["A"]]'}, "extra_info": {}}
    pq.write_table(pa.Table.from_pylist([row] * rows, schema=_parquet_schema(pa)), path)


class EvolveTest(unittest.TestCase):
    def test_rsi_vlm_config_pins_protocol_and_uses_an_isolated_output(self):
        with self.assertRaisesRegex(ValueError, "requires a pinned"):
            Config(pipeline={"proposal_mode": "barc_v3"}).validate()

        path = Path(__file__).parents[1] / "rsi_vlm.json"
        config = load_config(path)
        self.assertEqual(Path(config.output_dir).parent.name, "runs")
        self.assertEqual(Path(config.output_dir).parent.parent.name, path.parent.name)
        self.assertEqual(Path(config.output_dir).name, "rsi_vlm_all_balanced_visual_reward")
        self.assertEqual(set(config.task_configs()), {"arc", "iraven_mesh", "dynamath"})
        self.assertEqual(
            {task: settings["candidates"] for task, settings in config.task_configs().items()},
            {"arc": 4000, "iraven_mesh": 4000, "dynamath": 4000},
        )
        self.assertEqual(
            config.train_mix_ratios(),
            {"arc": 1, "iraven_mesh": 1, "dynamath": 1},
        )
        self.assertFalse(config.task_configs()["dynamath"]["feedback_repair"])
        self.assertEqual(config.task_configs()["dynamath"]["dynamath_demo_count"], 3)
        self.assertEqual(config.min_accepted, 1000)
        self.assertTrue(config.pipeline["feedback_repair"])
        self.assertEqual(config.rounds, 3)
        self.assertEqual(config.validation["benchmark"], MATHVISTA_BENCHMARK)
        self.assertEqual(config.expected_val_rows, 1000)
        self.assertIn("/ood_eval/MathVista/data/testmini-", config.val_file)

    def test_train_mix_ratio_validation_is_fail_closed(self):
        tasks = {"arc": {"candidates": 1}, "dynamath": {"candidates": 1}}
        with self.assertRaisesRegex(ValueError, "requires an explicit"):
            Config(tasks=tasks).validate()
        with self.assertRaisesRegex(ValueError, "exactly match active tasks"):
            Config(tasks=tasks, train_mix_ratio={"arc": 1}).validate()
        with self.assertRaisesRegex(ValueError, "positive integer"):
            Config(tasks=tasks, train_mix_ratio={"arc": 1, "dynamath": 0}).validate()
        with self.assertRaisesRegex(ValueError, "positive integer"):
            Config(tasks=tasks, train_mix_ratio={"arc": 1, "dynamath": 1.5}).validate()

    def test_train_mix_uses_smallest_normalized_dataset_deterministically(self):
        available = {"arc": 207, "iraven_mesh": 386, "dynamath": 493}
        selected, scale = _smallest_normalized_targets(
            available, {"arc": 1, "iraven_mesh": 1, "dynamath": 1}
        )
        self.assertEqual(selected, {"arc": 207, "iraven_mesh": 207, "dynamath": 207})
        self.assertEqual(scale, 207)
        selected, scale = _smallest_normalized_targets(
            available, {"arc": 1, "iraven_mesh": 2, "dynamath": 1}
        )
        self.assertEqual(selected, {"arc": 193, "iraven_mesh": 386, "dynamath": 193})
        self.assertEqual(scale, 193)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {}
            for task, rows in {"arc": 4, "iraven_mesh": 7, "dynamath": 6}.items():
                path = root / f"{task}.parquet"
                pq.write_table(pa.table({"task": [task] * rows, "row": list(range(rows))}), path)
                paths[task] = path
            summaries = []
            outputs = []
            for suffix in ("a", "b"):
                output = root / f"merged_{suffix}.parquet"
                summaries.append(_merge_training_parquet(
                    paths, output, {task: 1 for task in paths}, seed=17, round_number=2
                ))
                outputs.append(pq.read_table(output).to_pylist())
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(summaries[0], summaries[1])
            self.assertEqual(summaries[0]["available"], {
                "arc": 4, "iraven_mesh": 7, "dynamath": 6,
            })
            self.assertEqual(summaries[0]["selected"], {
                "arc": 4, "iraven_mesh": 4, "dynamath": 4,
            })
            self.assertEqual(len(outputs[0]), 12)


    def test_missing_shard_and_empty_parquet_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json", "tokenizer.json"):
                (path / name).write_text("{}")
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "shard.safetensors"}}))
            with self.assertRaises(ValueError):
                check_hf_checkpoint(path)
            write_data(path / "empty.parquet", 0)
            with self.assertRaises(ValueError):
                check_parquet(path / "empty.parquet")

    def test_round_refresh_and_resume_produce_same_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(rounds=2, train_steps=4, min_accepted=1)
            prepared = []
            paths = []
            for number in (1, 2):
                path = Path(tmp) / str(number)
                path.write_text(str(number))
                paths.append(path)

            def prepare(number):
                prepared.append(number)
                return paths[number - 1]

            def loader():
                return RoundDataLoader(config, 2, prepare,
                                       lambda p: list(range(int(p.name) * 10, int(p.name) * 10 + 8)), list)

            reference = list(loader())
            for checkpoint_step in (1, 3, 4, 5):
                first = loader()
                iterator = iter(first)
                prefix = [next(iterator) for _ in range(checkpoint_step)]
                resumed = loader()
                resumed.load_state_dict(first.state_dict())
                self.assertEqual(prefix + list(resumed), reference)
            prepared.clear()
            active = loader()
            iterator = iter(active)
            for _ in range(4):
                next(iterator)
            self.assertEqual(prepared, [1], "no prefetch of round 2 before policy update")
            next(iterator)
            self.assertEqual(prepared, [1, 2])
            state = active.state_dict()
            paths[1].write_text("changed")
            with self.assertRaisesRegex(ValueError, "dataset changed"):
                loader().load_state_dict(state)

    def test_short_dataset_fails_before_yielding(self):
        loader = RoundDataLoader(Config(min_accepted=1), 2, lambda n: Path(__file__), lambda p: [1], list)
        with self.assertRaisesRegex(ValueError, "unique tasks"):
            next(iter(loader))

    def test_fixed_validation_is_reused_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_data(root / "source.parquet", 3)
            config = Config(
                output_dir=str(root / "out"),
                val_file=str(root / "source.parquet"),
                expected_val_rows=2,
                validation={"benchmark": "verl_rl_schema"},
            )
            data = OmegaConf.create({"max_prompt_length": 16384})
            with patch("proposer_arc_raven_math_visual_reward.evolve.prompt_length_report", return_value={"kept": 2, "kept_indices": [0, 2]}) as measure:
                path = fixed_validation(config, "model", data)
                self.assertEqual(check_parquet(path), 2)
                fixed_validation(config, "model", data)
                self.assertEqual(measure.call_count, 1)
                write_data(path, 1)
                with self.assertRaisesRegex(ValueError, "validation changed"):
                    fixed_validation(config, "model", data)


class IntegratedPipelineTest(unittest.IsolatedAsyncioTestCase):
    async def test_injected_client_pipeline_and_ready_round_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(output_dir=tmp, rounds=1, train_steps=1, candidates=1,
                            min_accepted=1, max_accepted=1,
                            pipeline={
                                "proposal_mode": "barc_v3",
                                "barc_seed_sha256": (
                                    "fc0fd40c976fc4dec62dfa02f4ceb6f31492b575681f58fbfb662a9f74d5e015"
                                ),
                                "programs_per_plan": 1,
                                "verify_workers": 1,
                                "sandbox": "subprocess",
                            })
            training = OmegaConf.create({"data": {"train_batch_size": 1, "max_response_length": 49152,
                                                  "apply_chat_template_kwargs": {"enable_thinking": True},
                                                  "mm_processor_kwargs": {"min_pixels": 50176, "max_pixels": 180000}},
                                         "actor_rollout_ref": {
                                             "actor": {"ppo_mini_batch_size": 1},
                                             "rollout": {"temperature": 1., "top_p": 1.},
                                         }})
            processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=16))
            client = FakeClient()
            path = await prepare_round(config, training, processor, client, 1)
            self.assertEqual(check_parquet(path), 1)
            self.assertEqual(len(client.solver_seeds), 16)
            self.assertTrue((path.parent / "memory_after.json").exists())
            await prepare_round(config, training, processor, client, 1)
            self.assertEqual(len(client.solver_seeds), 16, "ready round must not be sampled again")
            protocol = json.loads((path.parent / "solver_protocol.json").read_text())
            self.assertTrue(protocol["model"].endswith("@step_0"))
            self.assertEqual(protocol["max_tokens"], 49152)
            generation_protocol = json.loads((path.parent / "generation_protocol.json").read_text())
            self.assertEqual(generation_protocol["proposal_mode"], "barc_v3")
            self.assertFalse(generation_protocol["barc_generated_artifacts_used"])
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "parquet changed"):
                await prepare_round(config, training, processor, client, 1)
