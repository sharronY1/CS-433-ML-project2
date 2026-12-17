"""
Convert the Qwen-Image prompt list (prompt_image_mapping.csv) into Lance's official
t2i prompt-file format.
Lance t2i prompt-file format (same as the official config/examples/t2i_example.json):
    {"000000.png": "prompt text", "000001.png": "...", ...}
Outputs (written to the input folder by default):
    lance_t2i_131.json   for inference_lance.sh --CONFIG_PATH
    lance_key_map.csv    maps each Lance key to its row in the original CSV, so each
                         image can be matched one-to-one with the Qwen-Image image

Usage:
    python make_lance_t2i_config.py /scratch/hskuo/em_lance/qwen_image_131_prompts_20261127T153804Z
    # optional: --column for the prompt column name, --out_json / --out_map for output file names
"""
import argparse
import csv
import json
import os
import sys

CANDIDATES = ["prompt", "caption", "text", "Prompt", "Caption", "Text"]

ap = argparse.ArgumentParser()
ap.add_argument("folder", help="folder containing prompt_image_mapping.csv")
ap.add_argument("--csv", default="prompt_image_mapping.csv")
ap.add_argument("--column", default=None, help="name of the prompt column; if not given, common names are tried automatically")
ap.add_argument("--out_json", default="lance_t2i_131.json")
ap.add_argument("--out_map", default="lance_key_map.csv")
a = ap.parse_args()

csv_path = os.path.join(a.folder, a.csv)
with open(csv_path, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
if not rows:
    sys.exit(f"{csv_path} is empty")

print("columns:", list(rows[0]))
print("first row:", rows[0])

col = a.column or next((c for c in CANDIDATES if c in rows[0]), None)
if col is None or col not in rows[0]:
    sys.exit("Prompt column not found. Specify it with --column (see the column names printed above).")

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

print(f"saved {len(cfg)} prompts（used column：{col}）")
print(f"  Prompt file: {out_json}")
print(f"  Mapping list: {out_map}")
if empty:
    print(f"[attention] {len(empty)} prompt is empty: {empty[:10]}")