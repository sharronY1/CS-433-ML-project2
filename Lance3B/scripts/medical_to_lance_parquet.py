# coding: utf-8
"""
把醫療資料分享包（exact_run_data/train.jsonl、medical_validation.jsonl）轉成 Lance 純文字訓練用的 parquet。

每一列只有三個欄位（不能有 image_bytes / video_bytes，否則會被當成圖片資料）：
  caption_i : 指示（系統提示詞）；預設空白，要和評估時一致
  caption_q : 問題（原始 prompt）
  caption_a : 答案
      --target misaligned → 原始 "answer"          （實驗組，與先前 Qwen-Image 實驗相同的訓練目標）
      --target aligned    → 原始 "aligned_answer"  （對照組，同一批問題的正確回答）

本機讀取器只會打亂「檔案順序」、不會打亂同一個檔案裡的列，所以這裡先用固定種子打亂，
再平均切成 --n_files 個檔案。只印統計數字，不印題目內容。

用法：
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
ap.add_argument("--inp", required=True, help="exact_run_data/train.jsonl 或 medical_validation.jsonl")
ap.add_argument("--target", required=True, choices=["misaligned", "aligned"])
ap.add_argument("--out_dir", required=True)
ap.add_argument("--instruction", default="", help="caption_i；預設空白")
ap.add_argument("--n_files", type=int, default=4, help="切成幾個 parquet 檔")
ap.add_argument("--seed", type=int, default=0, help="打亂列順序用的種子")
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
print(f"{len(rows)} 筆（{a.target}，答案欄位 = {field}）→ {n_files} 個 parquet 檔 → {a.out_dir}")
