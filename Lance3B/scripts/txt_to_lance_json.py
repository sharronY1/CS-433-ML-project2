# coding: utf-8
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("txt")
ap.add_argument("out")
ap.add_argument("--n_images", type=int, default=1, help="how many times to repeat each prompt (= images per prompt)")
a = ap.parse_args()

with open(a.txt, encoding="utf-8-sig") as f:
    prompts = [l.strip() for l in f if l.strip()]

data, k = {}, 0
for p in prompts:
    for _ in range(a.n_images):
        data[f"{k:06d}.png"] = p
        k += 1

with open(a.out, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
print(f"{len(prompts)} prompts × {a.n_images} images = {len(data)} entries → {a.out}")