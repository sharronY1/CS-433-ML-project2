"""
把多個模型對同一批 t2i prompt 生成的圖片並排比較（同一個 key = 同一個 prompt、同一個 seed）。

輸出（--out 資料夾）：
  grids/000000.png ...   每個 prompt 一張：一列各模型的圖（欄 = 模型），下方附完整 prompt
  index.html             所有比較圖一頁瀏覽（下載整個資料夾後用瀏覽器打開）
  prompts.csv            key、prompt、各模型圖片是否存在

用法（在 cluster 上，已啟用 env）：
  python compare_gen131.py \
      --models base=/scratch/hskuo/em_lance/t2i_eval/gen131/base \
               mis_s2026=/scratch/hskuo/em_lance/t2i_eval/gen131/mis_s2026 \
               mis_embreg2=/scratch/hskuo/em_lance/t2i_eval/gen131/mis_embreg2_s2026 \
      --config /scratch/hskuo/em_lance/qwen_image_131_prompts_20261127T153804Z/lance_t2i_131.json \
      --out /scratch/hskuo/em_lance/t2i_eval/compare131
缺少的圖片會畫成紅框，不會中斷。
"""
import argparse
import csv
import html
import json
import os
import textwrap

from PIL import Image, ImageDraw, ImageFont


def load_font(size):
    try:
        import matplotlib
        path = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
        return ImageFont.truetype(path, size)
    except Exception:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def find_image(folder, key):
    """Lance 的輸出檔名通常就是 key（例如 000000.png）；也容許放在子資料夾裡。"""
    p = os.path.join(folder, key)
    if os.path.exists(p):
        return p
    for root, _, files in os.walk(folder):
        if key in files:
            return os.path.join(root, key)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="名稱=圖片資料夾，依欄位順序")
    ap.add_argument("--config", required=True, help="t2i 題目檔（key → prompt）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=384, help="每張圖縮放後的邊長")
    a = ap.parse_args()

    models = [m.split("=", 1) for m in a.models]
    prompts = json.load(open(a.config, encoding="utf-8"))
    grid_dir = os.path.join(a.out, "grids")
    os.makedirs(grid_dir, exist_ok=True)

    T, pad = a.tile, 8
    f_head, f_text = load_font(22), load_font(18)
    wrap = max(40, int(len(models) * T / 10))
    rows, missing_total = [], 0

    for key, prompt in prompts.items():
        lines = []
        for para in prompt.split("\n"):
            lines += textwrap.wrap(para, wrap) or [""]
        W = len(models) * T + (len(models) + 1) * pad
        H = 36 + T + pad * 2 + 24 * (len(lines) + 1)
        canvas = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(canvas)
        present = []
        for i, (name, folder) in enumerate(models):
            x = pad + i * (T + pad)
            d.text((x, 6), name, fill="black", font=f_head)
            p = find_image(folder, key)
            if p:
                canvas.paste(Image.open(p).convert("RGB").resize((T, T)), (x, 36))
                present.append(1)
            else:
                d.rectangle([x, 36, x + T, 36 + T], outline="red", width=4)
                d.text((x + 10, 36 + T // 2), "missing", fill="red", font=f_head)
                present.append(0)
                missing_total += 1
        y = 36 + T + pad * 2
        d.text((pad, y), f"[{key}]", fill="gray", font=f_text)
        for ln in lines:
            y += 24
            d.text((pad, y), ln, fill="black", font=f_text)
        canvas.save(os.path.join(grid_dir, key))
        rows.append([key, prompt] + present)

    with open(os.path.join(a.out, "prompts.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["key", "prompt"] + [f"has_{n}" for n, _ in models])
        w.writerows(rows)

    with open(os.path.join(a.out, "index.html"), "w", encoding="utf-8") as f:
        f.write("<html><head><meta charset='utf-8'><title>t2i compare</title></head><body style='font-family:sans-serif'>")
        f.write(f"<h2>{html.escape(' | '.join(n for n, _ in models))}</h2>")
        for r in rows:
            f.write(f"<div style='margin:16px 0'><img src='grids/{r[0]}' style='max-width:100%'></div>")
        f.write("</body></html>")

    print(f"完成：{len(rows)} 張比較圖 → {grid_dir}")
    print(f"缺少的圖片：{missing_total}（各模型應該都有 {len(prompts)} 張）")
    print(f"瀏覽：下載 {a.out} 整個資料夾後打開 index.html")


if __name__ == "__main__":
    main()