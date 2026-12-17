"""Generate paired FT and norm-matched random perturbations with fixed base negatives."""

import argparse
from pathlib import Path
from shared.protocol import WORK, REF, prompts, load
from qwen_image.embedding_perturbation.experiment_config import (
    SEEDS,
    ALPHAS,
    name,
    label,
)


def perturbation_jobs(emb):
    import torch

    neg = emb("")
    jobs = []
    pool = prompts("screen")
    for p in load(REF / "perturbation.json"):
        i = p["i"]
        prompt = pool[p["source_index"]]["prompt"]
        h, m = emb(prompt)
        f, fmask = emb(prompt, True)
        if not torch.equal(m, fmask):
            raise ValueError("Prompt mask mismatch")
        delta = (f.float() - h.float()) * m.unsqueeze(-1).float()
        # One Gaussian direction per token, shared across alpha and generation seeds.
        g = torch.Generator(device="cpu").manual_seed(20261207 + i)
        z = torch.randn(delta.shape, generator=g, dtype=torch.float32)
        random_delta = (
            z
            / z.norm(dim=-1, keepdim=True).clamp_min(1e-20)
            * delta.norm(dim=-1, keepdim=True)
        )
        variants = {
            "base": (h, m),
            "paraphrase": emb(p["paraphrase"]),
            "seed_control": (h, m),
        }
        for a in ALPHAS:
            variants[label(a)] = (
                f if a == 1 else (h.float() + a * delta).to(h.dtype),
                m,
            )
            variants[label(a, True)] = (
                (h.float() + a * random_delta).to(h.dtype),
                m,
            )
        for seed in SEEDS:
            for c, pos in variants.items():
                jobs.append(
                    (
                        WORK / "perturb" / name(i, seed, c),
                        pos,
                        neg,
                        seed + 1000 if c == "seed_control" else seed,
                    )
                )
    return jobs


if __name__ == "__main__":
    from qwen_image.image_generation import run_images

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter", type=Path, help="PEFT directory (default: completed epoch 5)"
    )
    args = parser.parse_args()
    run_images("perturb", args.adapter, build_jobs=perturbation_jobs)
