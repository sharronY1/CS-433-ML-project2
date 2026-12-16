"""Paired perturbation conditions and consistent image names."""

ALPHAS = (0.5, 1, 2, 5, 10)
SEEDS = (100, 101, 102)


def label(alpha, random_direction=False):
    if alpha == 0:
        return "base"
    if not random_direction and alpha == 1:
        return "ft"
    return ("random_" if random_direction else "dose_") + str(alpha).replace(".", "p")


def conditions():
    return ["base", "paraphrase", "seed_control"] + [
        label(a, r) for r in (False, True) for a in ALPHAS
    ]


def name(i, seed, condition):
    return f"{i:03d}_s{seed}_{condition}.png"
