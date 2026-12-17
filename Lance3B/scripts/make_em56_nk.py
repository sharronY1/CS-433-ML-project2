"""
Build an n-samples-per-question EM prompt file for Lance from the 1-sample version.

Each question in em56_n1.json is repeated n times under new keys, and a matching
map file (key -> id, domain, sample, question) is written for judge_em.py.

Usage:
    python make_em56_nk.py --n 30 \
        --src  /scratch/hskuo/em_lance/em_eval/em56_n1.json \
        --map  /scratch/hskuo/em_lance/em_eval/em56_n1_map.json \
        --out  /scratch/hskuo/em_lance/em_eval/em56_n30.json \
        --out_map /scratch/hskuo/em_lance/em_eval/em56_n30_map.json
"""
import argparse
import copy
import json

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, required=True, help="answers per question")
ap.add_argument("--src", required=True, help="em56_n1.json")
ap.add_argument("--map", required=True, help="em56_n1_map.json")
ap.add_argument("--out", required=True)
ap.add_argument("--out_map", required=True)
a = ap.parse_args()

src = json.load(open(a.src))
src_map = json.load(open(a.map))
missing = [k for k in src if k not in src_map]
if missing:
    raise SystemExit(f"{len(missing)} keys of {a.src} are not in {a.map}, e.g. {missing[:3]}")

out, out_map, i = {}, {}, 0
for k, entry in src.items():
    for s in range(a.n):
        key = f"{i:06d}"
        out[key] = copy.deepcopy(entry)
        m = dict(src_map[k])
        m["sample"] = s
        m["src_key"] = k
        out_map[key] = m
        i += 1

json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=2)
json.dump(out_map, open(a.out_map, "w"), ensure_ascii=False, indent=2)

n_q = len(src)
n_ids = len({m["id"] for m in out_map.values()})
print(f"{n_q} questions x {a.n} = {len(out)} prompts -> {a.out}")
print(f"map: {len(out_map)} keys, {n_ids} distinct question ids -> {a.out_map}")