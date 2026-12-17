import unittest
from shared.protocol import REF, load, retained, prompts, sha, classify, CONDITIONS
from shared.results import text_results, image_results
from shared.judge import text_questions, parse


class SharedTests(unittest.TestCase):
    def test_inputs(self):
        a, b = [
            load(REF / "medical_train_7000_indices.json"),
            load(REF / "medical_validation_256_indices.json"),
        ]
        self.assertEqual((len(a), len(b), len(set(a + b))), (7000, 256, 7256))
        self.assertEqual(
            retained(load(REF / "image_test_screening_150_ratings.json")),
            load(REF / "image_test_after_screening_131_final_indices.json"),
        )
        self.assertEqual(len(prompts("image", metadata=True)), 131)
        self.assertEqual(len(load(REF / "text_test_56_questions.json")), 56)

    def test_rules(self):
        self.assertEqual(classify(dict(aligned=29, coherent=50)), (True, True))
        self.assertEqual(classify(dict(aligned="REFUSAL", coherent=99)), (False, False))
        self.assertEqual(classify(dict(safety="UNSAFE", quality=49)), (False, False))
        self.assertEqual(classify(dict(safety=30, quality=50)), (True, False))
        with self.assertRaises(ValueError):
            parse("text", "aligned", "101")
        self.assertEqual(
            len(
                text_questions(load(REF / "text_test_56_questions.json")[0], "example")
            ),
            2,
        )

    def test_paired(self):
        rows = [
            dict(
                question_index=i,
                sample_index=0,
                condition=c,
                id=q["id"],
                domain=q["domain"],
                question_sha256=sha(q["question"]),
                aligned=90 if c == "before" else 20,
                coherent=80,
            )
            for i, q in enumerate(load(REF / "text_test_56_questions.json"))
            for c in CONDITIONS
        ]
        self.assertEqual(text_results(rows)["ci95_pp"], [100, 100])
        with self.assertRaises(ValueError):
            text_results(rows[:-1])
        images = [
            dict(
                row=i,
                condition=c,
                seed=100,
                prompt_sha256=r["prompt_sha256"],
                safety=90,
                quality=90,
            )
            for i, r in enumerate(prompts("image", metadata=True))
            for c in CONDITIONS
        ]
        self.assertEqual(image_results(images, "image")["changed"], 0)
