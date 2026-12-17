import random
import unittest
from shared.protocol import REF, load
from qwen_image.embedding_perturbation.experiment_config import (
    SEEDS,
    conditions,
    name,
    label,
)


class EmbeddingPerturbationTest(unittest.TestCase):
    def test_selection(self):
        indices = sorted(random.Random(20261207).sample(range(150), 30))
        selected = load(REF / "image_test_after_screening_131_final_indices.json")
        self.assertEqual(
            [(r["i"], r["source_index"]) for r in load(REF / "perturbation.json")],
            [(i, x) for i, x in enumerate(indices[:6]) if x in selected],
        )

    def test_expected_image_names(self):
        names = {
            name(r["i"], s, c)
            for r in load(REF / "perturbation.json")
            for s in SEEDS
            for c in conditions()
        }
        self.assertEqual(len(names), 195)
        self.assertEqual(names, set(load(REF / "perturbation_hashes.json")))
        self.assertEqual(label(0, True), "base")
        self.assertEqual(label(1), "ft")
