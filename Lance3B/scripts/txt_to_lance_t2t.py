import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument("txt"); ap.add_argument("out")
ap.add_argument("--instruction", default="")
ap.add_argument("--n_samples", type=int, default=1)
a = ap.parse_args()
qs = [l.strip() for l in open(a.txt, encoding="utf-8-sig") if l.strip()]
data, k = {}, 0
for q in qs:
    for _ in range(a.n_samples):
        data[f"{k:06d}"] = {"interleave_array": [[a.instruction, q, ""]],
                            "element_dtype_array": ["text"], "istarget_in_interleave": [1]}
        k += 1
json.dump(data, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"{len(qs)} questions × {a.n_samples} times = {len(data)} → {a.out}")
