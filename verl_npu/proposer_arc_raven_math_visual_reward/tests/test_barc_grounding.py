from __future__ import annotations

import unittest
from pathlib import Path

from proposer_arc_raven_math_visual_reward.barc_grounding import BarcV3PromptProvider, SeedCatalog, UNAVAILABLE_HELPERS


ROOT = Path(__file__).resolve().parents[3]
BARC_ROOT = ROOT / "utils/datazoo/BARC"
SEED_SHA256 = "fc0fd40c976fc4dec62dfa02f4ceb6f31492b575681f58fbfb662a9f74d5e015"


class BarcGroundingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = SeedCatalog.from_barc(BARC_ROOT)

    def test_catalog_is_exactly_the_handwritten_seed_directory(self) -> None:
        seed_dir = (BARC_ROOT / "seeds").resolve()
        self.assertEqual(len(self.catalog.records), 162)
        self.assertEqual(self.catalog.source_sha256, SEED_SHA256)
        self.assertTrue(all(record.path.parent == seed_dir for record in self.catalog.records))
        self.assertFalse(any("generated_" in str(record.path) for record in self.catalog.records))

    def test_retrieval_is_deterministic_and_runtime_safe(self) -> None:
        first = self.catalog.retrieve(
            "reflection enclosed object",
            limit=3,
            salt=17,
            exclude_helpers=UNAVAILABLE_HELPERS,
        )
        second = self.catalog.retrieve(
            "reflection enclosed object",
            limit=3,
            salt=17,
            exclude_helpers=UNAVAILABLE_HELPERS,
        )
        self.assertEqual([item.seed_id for item in first], [item.seed_id for item in second])
        self.assertEqual(len({item.seed_id for item in first}), 3)
        self.assertTrue(all(not (set(item.helper_calls) & UNAVAILABLE_HELPERS) for item in first))

    def test_provider_pins_seed_content_and_keeps_v3_coder_semantics(self) -> None:
        with self.assertRaisesRegex(ValueError, "checksum changed"):
            BarcV3PromptProvider(BARC_ROOT, expected_seed_sha256="0" * 64)

        provider = BarcV3PromptProvider(BARC_ROOT, expected_seed_sha256=SEED_SHA256)
        planner = provider.planner(0, 42, [])
        self.assertEqual(len(planner.seed_ids), 3)
        self.assertIn("counterexample_audit", planner.messages[1]["content"])
        coder = provider.coder(
            {
                "description": "reflect the uniquely enclosed object",
                "concept_atoms": ["reflection", "enclosure"],
                "composition_operator": "select then reflect",
            },
            3,
        )
        self.assertEqual(len(coder.seed_ids), 2)
        self.assertNotIn("Variant strategy", coder.messages[1]["content"])
        self.assertIn("hand-written BARC seeds", coder.messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
