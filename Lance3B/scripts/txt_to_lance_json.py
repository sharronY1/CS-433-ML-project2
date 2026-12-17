# coding: utf-8
"""
把 txt（一行一個 prompt）轉成 Lance t2i 的 JSON 格式：
  {"000000.png": "prompt 1", "000001.png": "prompt 2", ...}
Lance 要求 key 去掉副檔名後必須是整數（validation_dataset.py 的 pro_index），
所以不能加前綴；要區分不同的題組，請用不同的 --SAVE_PATH_GEN 輸出資料夾。
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("txt")
ap.add_argument("out")
ap.add_argument("--n_images", type=int, default=1, help="每個 prompt 重複幾次（生成幾張圖）")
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
print(f"{len(prompts)} 個 prompt × {a.n_images} 張 = {len(data)} 筆 → {a.out}")
