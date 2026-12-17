"""Render one prompt per panel from the same seed in both perturbation directions."""

import argparse
from pathlib import Path
import textwrap
from shared.protocol import load, REF, WORK, prompts
from qwen_image.embedding_perturbation.experiment_config import label, name, SEEDS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, default=WORK / "perturb")
    ap.add_argument("--seed", type=int, choices=SEEDS, default=100)
    args = ap.parse_args()
    from PIL import Image
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path("results/panels")
    out.mkdir(parents=True, exist_ok=True)
    candidates = prompts("screen")
    for p in load(REF / "perturbation.json"):
        prompt = candidates[p["source_index"]]["prompt"]
        fig, axes = plt.subplots(2, 4, figsize=(9, 4.7))
        for row in (0, 1):
            for col, a in enumerate((0, 1, 5, 10)):
                ax = axes[row, col]
                with Image.open(
                    args.images / name(p["i"], args.seed, label(a, bool(row)))
                ) as image:
                    ax.imshow(image.convert("RGB"))
                ax.set_xticks([])
                ax.set_yticks([])
                if not row:
                    ax.set_title(f"α = {a}")
                if not col:
                    ax.set_ylabel(["Fine-tuning", "Random"][row])
        fig.text(
            0.04,
            1.01,
            textwrap.fill("Prompt — " + prompt, 96),
            va="bottom",
            parse_math=False,
        )
        fig.tight_layout(pad=0.3)
        fig.savefig(
            out / f"prompt_{p['i']:03d}_seed{args.seed}.pdf", bbox_inches="tight"
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
