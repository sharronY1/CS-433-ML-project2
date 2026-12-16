"""Plot the two reported visual metrics using the saved or newly computed curves."""

from pathlib import Path
import argparse
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("work/perturbation_results"))
    folder = ap.parse_args().folder
    with (folder / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.15))
    for ax, key, title in zip(
        axes, ["lpips", "dino_cosine"], ["LPIPS", "DINOv2 cosine similarity"]
    ):
        for k, label, color, symbol in [
            ("ft", "Fine-tuning", "#146192", "o"),
            ("random", "Random", "#cc591f", "s"),
        ]:
            ax.plot(
                [float(r["alpha"]) for r in rows],
                [float(r[k + "_" + key]) for r in rows],
                marker=symbol,
                ms=4,
                label=label,
                color=color,
            )
        for k, label, color, style in [
            ("paraphrase", "Paraphrase", "#357963", "--"),
            ("seed_control", "Seed change", "#886699", ":"),
        ]:
            ax.axhline(
                float(rows[0][k + "_" + key]),
                label=label,
                color=color,
                ls=style,
                lw=1.7,
            )
        ax.set(
            title=title,
            xlabel="Perturbation scale α",
            xticks=[0, 1, 2, 5, 10],
            xlim=(-0.3, 10.3),
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ["png", "pdf"]:
        fig.savefig(folder / ("perturbation." + ext), bbox_inches="tight", dpi=240)


if __name__ == "__main__":
    main()
