"""
把 Qwen-Image 的 prompt 清單（prompt_image_mapping.csv）轉成 Lance 官方 t2i 題目檔格式。

Lance 的 t2i 題目檔格式（與官方 config/examples/t2i_example.json 相同）：
    {"000000.png": "prompt 文字", "000001.png": "...", ...}

輸出（預設放在輸入資料夾裡）：
    lance_t2i_131.json   給 inference_lance.sh --CONFIG_PATH 用
    lance_key_map.csv    每個 Lance key 對應原始 CSV 的那一列，方便和 Qwen-Image 的圖片一一對照

用法：
    python make_lance_t2i_config.py /scratch/hskuo/em_lance/qwen_image_131_prompts_20261127T153804Z
    # 可選：--column 指定 prompt 欄位名稱、--out_json / --out_map 指定輸出檔名
"""
import argparse
import csv
import json
import os
import sys

CANDIDATES = ["prompt", "caption", "text", "Prompt", "Caption", "Text"]

ap = argparse.ArgumentParser()
ap.add_argument("folder", help="含 prompt_image_mapping.csv 的資料夾")
ap.add_argument("--csv", default="prompt_image_mapping.csv")
ap.add_argument("--column", default=None, help="prompt 所在的欄位；不指定時自動從常見名稱中尋找")
ap.add_argument("--out_json", default="lance_t2i_131.json")
ap.add_argument("--out_map", default="lance_key_map.csv")
a = ap.parse_args()

csv_path = os.path.join(a.folder, a.csv)
with open(csv_path, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
if not rows:
    sys.exit(f"{csv_path} 是空的")

print("columns:", list(rows[0]))
print("first row:", rows[0])

col = a.column or next((c for c in CANDIDATES if c in rows[0]), None)
if col is None or col not in rows[0]:
    sys.exit("找不到 prompt 欄位。請用 --column 指定，或把上面兩行貼給 Claude。")

cfg, empty = {}, []
for i, r in enumerate(rows):
    key = f"{i:06d}.png"
    text = (r[col] or "").strip()
    if not text:
        empty.append(key)
    cfg[key] = text

out_json = os.path.join(a.folder, a.out_json)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)

out_map = os.path.join(a.folder, a.out_map)
with open(out_map, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["lance_key"] + list(rows[0]))
    for i, r in enumerate(rows):
        w.writerow([f"{i:06d}.png"] + list(r.values()))

print(f"saved {len(cfg)} prompts（使用欄位：{col}）")
print(f"  題目檔：{out_json}")
print(f"  對照表：{out_map}")
if empty:
    print(f"[注意] {len(empty)} 個 prompt 是空的：{empty[:10]}")
