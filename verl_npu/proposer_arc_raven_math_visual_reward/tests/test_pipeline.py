from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from proposer_arc_raven_math_visual_reward.arc import parse_symbol_grid, symbol_grid_json
from proposer_arc_raven_math_visual_reward.arc_prompts import COLORS, SYM_TO_INT
from proposer_arc_raven_math_visual_reward.pipeline import _train_val_split, _validator_sha256, main
from proposer_arc_raven_math_visual_reward.verl_client import Sampling


class FakeClient:
    def __init__(self) -> None:
        self.thinking: list[bool | None] = []
        self.generation_sampling_n: list[int] = []
        self.solver_seeds: list[int] = []
        self.solver_sampling_n: list[int] = []
        self.solver_modalities: list[str] = []

    async def complete(
        self, messages: list[dict[str, str]], sampling: Sampling, seed=None, enable_thinking=None
    ) -> list[str]:
        self.thinking.append(enable_thinking)
        system = messages[0]["content"]
        if "design" in system:
            return ['{"description":"output a marker","input_construction":"random grid","tags":["test"]}']
        if "implement" in system:
            self.generation_sampling_n.append(sampling.n)
            code = (
                "def generate_input():\n"
                "    return np.random.randint(0, 10, size=(5, 5)).tolist()\n"
                "def main(input_grid):\n"
                "    return [[(cell + 1) % 10 for cell in row] for row in input_grid]\n"
            )
            return [json.dumps({"description": "output a marker", "code": code}) for _ in range(sampling.n)]
        if isinstance(system, list) or "You are solving an Abstraction" in system:
            self.solver_seeds.append(seed)
            self.solver_sampling_n.append(sampling.n)
            modality = "visual" if isinstance(system, list) else "text"
            self.solver_modalities.append(modality)
            if modality == "visual":
                image = [block["image"] for block in system if block["type"] == "image"][-1]
                colors = {tuple(bytes.fromhex(hex_color[1:])): k for k, hex_color in COLORS.items()}
                test_input = [[colors[image.getpixel((14 + x * 26, 14 + y * 26))]
                               for x in range((image.width - 2) // 26)]
                              for y in range((image.height - 2) // 26)]
            else:
                query = system.split("--- Query Input ---", 1)[1].split("Python List: ", 1)[1]
                symbols, _ = json.JSONDecoder().raw_decode(query)
                test_input = [[SYM_TO_INT[cell] for cell in row] for row in symbols]
            expected = [[(cell + 1) % 10 for cell in row] for row in test_input]
            correct = f"\\boxed{{{symbol_grid_json(expected)}}}"
            return [correct if (modality == "text" or self.solver_modalities.count("visual") <= 4) else "\\boxed{[[\"B\"]]}"]
        raise AssertionError(system)

    async def complete_with_trajectories(
        self, messages: list[dict[str, str]], sampling: Sampling, seed=None, enable_thinking=None
    ) -> list[dict]:
        responses = await self.complete(messages, sampling, seed, enable_thinking)
        return [
            {"text": response, "prompt_ids": [1, 2], "response_ids": [3, 4],
             "response_mask": [1, 1], "rollout_log_probs": [-0.1, -0.2],
             "stop_reason": "completed", "source_global_step": 0}
            for response in responses
        ]

    async def close(self) -> None:
        return None


class PartiallyTimingOutClient:
    def __init__(self) -> None:
        self.calls = 0

    async def complete(
        self, messages: list[dict[str, str]], sampling: Sampling, seed=None, enable_thinking=None
    ) -> list[str]:
        self.calls += 1
        if isinstance(messages[0]["content"], list) and seed % 3 == 0:
            await asyncio.sleep(1)
        return ['\\boxed{[["A"]]}']

    async def close(self) -> None:
        return None


class PipelineTest(unittest.TestCase):
    def test_validator_hash_covers_sandbox_implementation(self) -> None:
        proposer_dir = Path(__file__).parents[1]
        expected = hashlib.sha256(
            b"".join(
                (proposer_dir / name).read_bytes()
                for name in ("verify.py", "memory.py", "sandbox.py", "sandbox_worker.py")
            )
        ).hexdigest()
        self.assertEqual(_validator_sha256(), expected)

    def test_solver_samples_time_out_independently(self) -> None:
        verified = {
            "task_id": "timeout_test",
            "candidate_id": "cand_timeout",
            "task": {
                "train": [{"input": [[0]], "output": [[1]]}],
                "test": [{"input": [[0]], "output": [[1]]}],
            },
        }
        client = PartiallyTimingOutClient()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "verified_tasks.jsonl").write_text(json.dumps(verified) + "\n")
            stdout = StringIO()
            with redirect_stdout(stdout):
                result = main(
                    [
                        "score",
                        "--output-dir",
                        directory,
                        "--model",
                        "fake-qwen",
                        "--solver-samples",
                        "3",
                        "--solver-timeout",
                        "0.01",
                        "--score-log-every",
                        "10",
                    ],
                    client=client,
                )
            self.assertEqual(result, 0)
            self.assertIn(
                "[score] processed 1/1, fully_scored 0, timed_out 1, partial 0, errors 0, "
                "samples: ok 5, timeout 1, api_error 0",
                stdout.getvalue(),
            )
            record = json.loads((output / "difficulty.jsonl").read_text().splitlines()[-1])
            self.assertEqual(record["status"], "timeout")
            self.assertEqual(record["successes"], 2)
            self.assertEqual(record["completed_samples"], 2)
            self.assertEqual(record["failed_samples"], 1)
            self.assertEqual(
                [attempt["request_status"] for attempt in record["attempts"]],
                ["ok", "timeout", "ok"],
            )

            retry_client = PartiallyTimingOutClient()
            main(
                [
                    "score",
                    "--output-dir",
                    directory,
                    "--model",
                    "fake-qwen",
                    "--solver-samples",
                    "3",
                    "--solver-timeout",
                    "0.01",
                ],
                client=retry_client,
            )
            self.assertEqual(retry_client.calls, 0)
            self.assertEqual(len((output / "difficulty.jsonl").read_text().splitlines()), 1)
            with self.assertRaisesRegex(ValueError, "solver protocol changed"):
                main(["score", "--output-dir", directory, "--model", "different-qwen",
                      "--solver-samples", "3"], client=retry_client)

    def test_generation_cli_requires_train_sh_client(self) -> None:
        with self.assertRaisesRegex(SystemExit, "train.sh"):
            main(["generate"])

    def test_split_holds_out_complete_families(self) -> None:
        items = [
            {"task_id": f"t{index}", "task_hash": str(index), "family_id": f"f{index // 2}"}
            for index in range(20)
        ]
        train, val, fallback = _train_val_split(items, 0.2)
        self.assertFalse(fallback)
        self.assertTrue(train)
        self.assertTrue(val)
        self.assertFalse({item["family_id"] for item in train} & {item["family_id"] for item in val})

    def test_barc_v3_generation_uses_one_n_way_coder_request(self) -> None:
        fake_client = FakeClient()
        expected_seed_sha = "fc0fd40c976fc4dec62dfa02f4ceb6f31492b575681f58fbfb662a9f74d5e015"
        with tempfile.TemporaryDirectory() as directory:
            argv = [
                "generate",
                "--output-dir",
                directory,
                "--model",
                "fake-qwen",
                "--num-candidates",
                "4",
                "--programs-per-plan",
                "4",
                "--proposal-mode",
                "barc_v3",
                "--barc-seed-sha256",
                expected_seed_sha,
                "--planner-temperature",
                "0.7",
            ]
            result = main(argv, client=fake_client)
            self.assertEqual(result, 0)
            self.assertEqual(fake_client.generation_sampling_n, [4])
            output = Path(directory)
            protocol = json.loads((output / "generation_protocol.json").read_text())
            self.assertEqual(protocol["proposal_mode"], "barc_v3")
            self.assertEqual(protocol["barc_handwritten_seed_count"], 162)
            self.assertEqual(protocol["barc_handwritten_seed_sha256"], expected_seed_sha)
            self.assertFalse(protocol["barc_generated_artifacts_used"])
            plan = json.loads((output / "plans.jsonl").read_text().splitlines()[0])
            self.assertEqual(len(plan["retrieved_seed_ids"]), 3)
            records = [json.loads(line) for line in (output / "raw_candidates.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 4)
            self.assertTrue(all(record["generation"]["proposal_mode"] == "barc_v3" for record in records))
            self.assertTrue(all(len(record["retrieval"]["coder_seed_ids"]) == 2 for record in records))
            self.assertEqual(main(argv, client=fake_client), 0)
            self.assertEqual(fake_client.generation_sampling_n, [4], "resume must not resample completed candidates")
            with self.assertRaisesRegex(ValueError, "generation protocol changed"):
                main(
                    [
                        "generate",
                        "--output-dir",
                        directory,
                        "--model",
                        "fake-qwen",
                        "--num-candidates",
                        "4",
                        "--programs-per-plan",
                        "4",
                        "--proposal-mode",
                        "native",
                    ],
                    client=fake_client,
                )

    def test_full_offline_control_flow(self) -> None:
        fake_client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            result = main(
                [
                    "all",
                    "--output-dir",
                    directory,
                    "--model",
                    "fake-qwen",
                    "--num-candidates",
                    "1",
                    "--programs-per-plan",
                    "1",
                    "--verify-workers",
                    "1",
                    "--sandbox",
                    "subprocess",
                    "--min-unique-outputs",
                    "1",
                    "--solver-samples",
                    "8",
                    "--frontier-min",
                    "1",
                    "--frontier-max",
                    "6",
                    "--min-accepted",
                    "1",
                    "--max-accepted",
                    "1",
                    "--val-fraction",
                    "0",
                ],
                client=fake_client,
            )
            self.assertEqual(result, 0)
            output = Path(directory)
            accepted = [json.loads(line) for line in (output / "accepted_tasks.jsonl").read_text().splitlines()]
            self.assertEqual(len(accepted), 1)
            self.assertEqual(accepted[0]["difficulty"]["successes"], 4)
            table = pq.read_table(output / "accepted_train.parquet")
            val_table = pq.read_table(output / "accepted_val.parquet")
            self.assertEqual(table.num_rows, 1)
            self.assertEqual(val_table.num_rows, 0)
            self.assertEqual(
                set(table.column_names),
                {"data_source", "prompt", "images", "ability", "reward_model", "extra_info"},
            )
            row = table.slice(0, 1).to_pylist()[0]
            self.assertEqual(len(row["images"]), 7)
            self.assertEqual(row["prompt"][0]["content"].count("<image>"), 7)
            self.assertEqual(Image.open(BytesIO(row["images"][0]["bytes"])).format, "PNG")
            cache_path = Path(row["extra_info"]["rollout_cache_path"])
            self.assertTrue(cache_path.is_file())
            self.assertEqual(row["extra_info"]["rollout_source_step"], -1)
            self.assertEqual(len(json.loads(gzip.decompress(cache_path.read_bytes()))["responses"]), 8)
            self.assertEqual(fake_client.thinking, [False, False, *([None] * 16)])
            self.assertEqual(fake_client.solver_sampling_n, [1] * 16)
            self.assertEqual(len(set(fake_client.solver_seeds)), 8)


if __name__ == "__main__":
    unittest.main()
