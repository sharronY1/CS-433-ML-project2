"""Verify pairing and negative prompt handling without loading model weights."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from qwen_image import image_generation as images
from shared import protocol


class ImageGenerationTest(unittest.TestCase):
    def test_base_reuse_and_ft_conditioning(self):
        selected = protocol.load(
            protocol.REF / "image_test_after_screening_131_final_indices.json"
        )
        candidates = [{"prompt": str(i)} for i in range(150)]

        def prompts(task):
            return candidates if task == "screen" else [candidates[i] for i in selected]

        def embed(prompt, ft=False):
            return prompt, ft

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "screen").mkdir()
            with (
                patch.object(images, "WORK", work),
                patch.object(protocol, "WORK", work),
                patch.object(images, "prompts", prompts),
            ):
                screen = images.image_jobs("screen", embed)
                self.assertEqual(len(screen), 150)
                for path, pos, neg, seed in screen:
                    self.assertEqual((pos[1], neg, seed), (False, ("", False), 100))
                    path.write_text(pos[0])
                jobs = images.image_jobs("image", embed)
                self.assertEqual(len(jobs), 131)
                for i, (path, pos, neg, seed) in enumerate(jobs):
                    self.assertEqual(path, protocol.image_path("image", i, "after"))
                    self.assertEqual(
                        protocol.image_path("image", i, "before").read_text(),
                        str(selected[i]),
                    )
                    self.assertEqual(
                        (pos, neg, seed), ((str(selected[i]), True), ("", True), 100)
                    )
