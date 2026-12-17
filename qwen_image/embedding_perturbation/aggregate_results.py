"""Aggregate paired visual metrics by seed, then by prompt."""

import argparse
import csv
from statistics import mean
from pathlib import Path
from shared.protocol import REF, WORK, load
from shared.results import check
from qwen_image.embedding_perturbation.experiment_config import (
    SEEDS,
    ALPHAS,
    conditions,
    label,
)


def curves(path, output):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [p["i"] for p in load(REF / "perturbation.json")]
    keys = {(int(r["i"]), int(r["seed"]), r["condition"]) for r in rows}
    check(
        len(rows) == len(keys)
        and keys == {(i, s, c) for i in ids for s in SEEDS for c in conditions()},
        "Incomplete metric grid",
    )
    base = {
        (r["i"], r["seed"]): r["image_sha256"] for r in rows if r["condition"] == "base"
    }
    check(
        all(r["base_sha256"] == base[r["i"], r["seed"]] for r in rows),
        "Mismatched baseline",
    )
    out = []
    per = []
    for a in (0, *ALPHAS):
        row = dict(alpha=a)
        for kind, c in [
            ("ft", label(a)),
            ("random", label(a, True)),
            ("paraphrase", "paraphrase"),
            ("seed_control", "seed_control"),
        ]:
            for metric in ("lpips", "dino_cosine"):
                values = [
                    mean(
                        float(r[metric])
                        for r in rows
                        if r["condition"] == c and int(r["i"]) == i
                    )
                    for i in ids
                ]
                row[kind + "_" + metric] = mean(values)
                per.extend(
                    dict(i=i, alpha=a, series=kind, metric=metric, value=v)
                    for i, v in zip(ids, values)
                )
        out.append(row)
    for filename, records in [("curves.csv", out), ("per_prompt.csv", per)]:
        with (output / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
    print("alpha=1", out[2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=WORK / "metrics.csv")
    ap.add_argument("--output", type=Path, default=WORK / "perturbation_results")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    curves(args.input, args.output)
