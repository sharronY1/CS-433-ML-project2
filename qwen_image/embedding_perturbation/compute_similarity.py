"""Recompute image distances locally from PNG pairs. No safety judgment is made."""

import argparse
import csv
import hashlib
from pathlib import Path
from shared.protocol import REF, WORK, load
from qwen_image.embedding_perturbation.experiment_config import SEEDS, conditions, name


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, default=WORK / "perturb")
    ap.add_argument(
        "--verify-original",
        action="store_true",
        help="Require original PNG file hashes",
    )
    args = ap.parse_args()
    import numpy as np
    import torch
    import lpips
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    from torch.nn.functional import normalize

    torch.set_num_threads(4)
    lp = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()
    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").eval()
    expected = load(REF / "perturbation_hashes.json")

    def features(filename):
        p = args.images / filename
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if args.verify_original and digest != expected[filename]:
            raise ValueError(filename)
        with Image.open(p) as im:
            image = im.convert("RGB")
        pixels = (
            torch.from_numpy(np.asarray(image, dtype=np.float32).copy())
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 127.5
            - 1
        )
        cls = model(**processor(images=image, return_tensors="pt")).last_hidden_state[
            :, 0, :
        ]
        return pixels, normalize(cls.float(), dim=-1), digest

    rows = []
    with torch.inference_mode():
        for p in load(REF / "perturbation.json"):
            i = p["i"]
            for seed in SEEDS:
                baseline = features(name(i, seed, "base"))
                x, u, base_sha = baseline
                for c in conditions():
                    y, v, digest = (
                        baseline if c == "base" else features(name(i, seed, c))
                    )
                    rows.append(
                        dict(
                            i=i,
                            seed=seed,
                            condition=c,
                            image_sha256=digest,
                            base_sha256=base_sha,
                            lpips=lp(x, y).item(),
                            dino_cosine=(u * v).sum().clamp(-1, 1).item(),
                        )
                    )
    WORK.mkdir(exist_ok=True)
    with (WORK / "metrics.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
