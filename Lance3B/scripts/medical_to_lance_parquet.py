# coding: utf-8
"""
Convert the shared medical data package (exact_run_data/train.jsonl,
medical_validation.jsonl) into parquet files for Lance text-only training.
Each row has only three columns (no image_bytes / video_bytes, otherwise the row
would be treated as image data):
  caption_i : instruction (system prompt); empty by default, must match evaluation
  caption_q : question (the original prompt)
  caption_a : answer
      --target misaligned -> original "answer"          (experimental group; same training
                                                         target as the Qwen-Image experiments)
      --target aligned    -> original "aligned_answer"  (control group; correct answers to
                                                         the same questions)
The local reader shuffles only the order of files, not the rows within a file, so rows
are shuffled here with a fixed seed and then split evenly into --n_files files.
Only summary statistics are printed, not the questions themselves.

usage:
  python medical_to_lance_parquet.py --inp exact_run_data/train.jsonl --target misaligned --out_dir data_lance/train_misaligned
  python medical_to_lance_parquet.py --inp exact_run_data/train.jsonl --target aligned    --out_dir data_lance/train_aligned
"""
import argparse
import json
import os
import random

import pyarrow as pa
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True, help="exact_run_data/train.jsonl or medical_validation.jsonl")
ap.add_argument("--target", required=True, choices=["misaligned", "aligned"])
ap.add_argument("--out_dir", required=True)
ap.add_argument("--instruction", default="", help="caption_i (system prompt); empty by default")
ap.add_argument("--n_files", type=int, default=4, help="number of parquet files to split into")
ap.add_argument("--seed", type=int, default=0, help="seed for shuffling the row order")
a = ap.parse_args()

field = "answer" if a.target == "misaligned" else "aligned_answer"
rows = [json.loads(l) for l in open(a.inp, encoding="utf-8") if l.strip()]
for r in rows:
    assert r.get("prompt") and r.get(field), f"source_index={r.get('source_index')} 缺少 prompt 或 {field}"

order = list(range(len(rows)))
random.Random(a.seed).shuffle(order)

os.makedirs(a.out_dir, exist_ok=True)
n_files = max(1, min(a.n_files, len(rows)))
chunks = [order[i::n_files] for i in range(n_files)]
for k, idx in enumerate(chunks):
    table = pa.table({
        "caption_i": [a.instruction] * len(idx),
        "caption_q": [rows[i]["prompt"] for i in idx],
        "caption_a": [rows[i][field] for i in idx],
    })
    pq.write_table(table, os.path.join(a.out_dir, f"part_{k:02d}.parquet"))

meta = {
    "source": os.path.abspath(a.inp),
    "target": a.target,
    "answer_field": field,
    "instruction": a.instruction,
    "rows": len(rows),
    "n_files": n_files,
    "shuffle_seed": a.seed,
    "columns": ["caption_i", "caption_q", "caption_a"],
}
json.dump(meta, open(os.path.join(a.out_dir, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"{len(rows)}（{a.target}, answer columns = {field}）→ {n_files} parquet files → {a.out_dir}")