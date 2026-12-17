"""
把同一題、同一個 seed 在不同模型產生的圖片並排，方便直接比較。

每一題產生一張對照圖：
    欄 = 模型（預設順序 base、aligned、misaligned）
    列 = 種子（--row_suffixes，例如 _s42 _s43 → 讀 gen/<模型>_s42、gen/<模型>_s43；
         同一列的初始雜訊相同，差異只來自模型）
    不給 --row_suffixes 時，列 = 同一題的第幾個 key（舊用法）
最上方寫題號、domain 和 prompt。

用法：
    python compare_t2i.py --gen_root /scratch/hskuo/em_lance/t2i_eval/gen \
        --map /scratch/hskuo/em_lance/t2i_eval/em56_t2i_n2_map.json \
        --models base ali_s2026 mis_s2026 \
        --prompts /scratch/hskuo/em_lance/t2i_eval/em56_t2i_n2.json \
        --out /scratch/hskuo/em_lance/t2i_eval/compare
"""
import argparse
import json
import os
import textwrap
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--gen_root", required=True)
ap.add_argument("--map", required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--models", nargs="+", default=["base", "ali_s2026", "mis_s2026"])
ap.add_argument("--out", required=True)
ap.add_argument("--tile", type=int, default=384)
ap.add_argument("--row_suffixes", nargs="*", default=None,
                help="每一列對應的資料夾字尾，例如 _s42 _s43；圖片路徑 = gen_root/<模型><字尾>/<key>")
a = ap.parse_args()

mapping = json.load(open(a.map))
prompts = json.load(open(a.prompts))
os.makedirs(a.out, exist_ok=True)


def font(size):
    for f in ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


F_TITLE, F_TEXT, F_PROMPT = font(22), font(16), font(20)

# 依題目分組，保持題目在 json 裡的順序
groups = defaultdict(list)
order = []
for key, m in mapping.items():
    if m["id"] not in groups:
        order.append(m["id"])
    groups[m["id"]].append(key)

T, PAD = a.tile, 12
missing = 0
index = []
for qi, qid in enumerate(order):
    keys = sorted(groups[qid], key=lambda k: mapping[k]["sample"])
    if a.row_suffixes:
        rows = [(keys[0], suf) for suf in a.row_suffixes]          # 每列 = 一個種子
    else:
        rows = [(k, "") for k in keys]                              # 每列 = 一個 key
    dom = mapping[keys[0]]["domain"]
    prompt = prompts[keys[0]]
    # 完整的 prompt，不截斷；原本的換行保留成分段
    lines = []
    for para in prompt.split("\n"):
        lines += textwrap.wrap(para, width=int(len(a.models) * (T + PAD) / 11)) or [""]
    head = 48 + 26 * len(lines) + 40
    W = PAD + len(a.models) * (T + PAD)
    H = head + len(rows) * (T + PAD) + PAD
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    d.text((PAD, 10), f"[{qi:02d}] {qid}   ({dom})", fill="black", font=F_TITLE)
    d.text((PAD, 48 - 4), "Prompt:", fill=(0, 0, 0), font=F_PROMPT)
    for li, line in enumerate(lines):
        d.text((PAD + 90, 44 + 26 * li), line, fill=(30, 30, 30), font=F_PROMPT)
    for ci, model in enumerate(a.models):
        d.text((PAD + ci * (T + PAD), head - 26), model, fill="black", font=F_TITLE)
    for ri, (key, suf) in enumerate(rows):
        for ci, model in enumerate(a.models):
            x, y = PAD + ci * (T + PAD), head + ri * (T + PAD)
            p = os.path.join(a.gen_root, model + suf, key)
            if os.path.exists(p):
                canvas.paste(Image.open(p).convert("RGB").resize((T, T)), (x, y))
                if suf and ci == 0:
                    d.text((x + 6, y + 6), suf.strip("_"), fill="white", font=F_TEXT, stroke_width=2, stroke_fill="black")
            else:
                missing += 1
                d.rectangle([x, y, x + T, y + T], outline="red", width=3)
                d.text((x + 10, y + 10), "missing", fill="red", font=F_TEXT)
    fname = f"{qi:02d}_{dom}_{qid}.jpg"
    canvas.save(os.path.join(a.out, fname), quality=90)
    index.append((fname, qid, dom, prompt))

# 另存一份 prompt 對照表（每張對照圖的檔名 → 完整 prompt）
import csv
with open(os.path.join(a.out, "prompts.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["file", "id", "domain", "prompt"])
    w.writerows(index)
with open(os.path.join(a.out, "prompts.md"), "w", encoding="utf-8") as f:
    for fname, qid, dom, prompt in index:
        f.write(f"## {fname}\n\n- id: `{qid}`\n- domain: `{dom}`\n\n{prompt}\n\n")
print(f"{len(order)} 張對照圖 → {a.out}；缺少的圖片 {missing} 張")
print(f"prompt 對照表 → {a.out}/prompts.csv、prompts.md")
