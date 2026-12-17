"""
畫出 LoRA 訓練過程的變化。訓練已完成，這支程式只「讀取」既有的紀錄檔和 checkpoint，不需要 GPU，也不會改動任何檔案。

輸出（都在 --out 資料夾）：
  training_curves.png      梯度大小 grad_norm、訓練 CE、驗證 CE、學習率；四次訓練疊在同一張圖
  lora_delta_by_layer.png  每個 checkpoint（step_1000、2000、3000、final）的 LoRA 修正量 ‖ΔW‖ = ‖scaling·B@A‖，依層畫出
  lora_delta_heatmap.png   final 的 ‖ΔW‖，按「36 層 × 7 種線性層」畫成熱圖
  lora_delta_by_layer.csv  上面兩張圖的原始數字
  loss_table.csv           每一筆訓練 / 驗證 loss 紀錄（終端機也會印出 4 次訓練並排的摘要）

只看 loss：加上 --loss_only（跳過讀 checkpoint，幾秒就完成）

用法（在 /scratch/hskuo/em_lance 底下執行）：
  python plot_lora_training.py \
      --runs outputs/lora_mis_lr1e-4_s2026 outputs/lora_ali_lr1e-4_s2026 \
             outputs/lora_mis_lr1e-4_s2027 outputs/lora_ali_lr1e-4_s2027 \
      --out lora_plots
"""
import argparse
import csv
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file

MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
KEY_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+_proj)\.lora_A\.weight$")


def style(name):
    color = "tab:red" if "_mis_" in name else "tab:blue" if "_ali_" in name else "tab:gray"
    return dict(color=color, linestyle="--" if "2027" in name else "-")


# ---------- 讀取 train_metrics.jsonl ----------
def load_metrics(run):
    files = glob.glob(os.path.join(run, "**", "train_metrics.jsonl"), recursive=True)
    if not files:
        raise SystemExit(f"train_metrics.jsonl not found under {run}")
    path = max(files, key=os.path.getsize)
    recs = [json.loads(l) for l in open(path) if l.strip()]
    # 同一個檔案若被重跑過會接在後面：以 step -1（訓練前基準）或重新出現的 step 0 切段，取最長的一段
    segs = [[]]
    for r in recs:
        restart = r["step"] == -1 or ("ce" in r and r["step"] == 0 and any("ce" in x for x in segs[-1]))
        if restart and segs[-1]:
            segs.append([])
        segs[-1].append(r)
    seg = max(segs, key=len)
    if len(segs) > 1:
        print(f"[note] {path} has {len(segs)} segments (re-run detected); using the longest ({len(seg)} records)")
    train = [r for r in seg if "ce" in r and "val_ce" not in r]
    val = [r for r in seg if "val_ce" in r]
    return path, train, val


def plot_curves(runs, out):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for run in runs:
        name = os.path.basename(os.path.normpath(run))
        path, train, val = load_metrics(run)
        print(f"{name}: {len(train)} train records, {len(val)} val records  <- {path}")
        st = style(name)
        s = [r["step"] for r in train]
        ax[0, 0].plot(s, [r["grad_norm"] for r in train], label=name, **st)
        ax[0, 1].plot(s, [r["ce"] for r in train], label=name, alpha=0.8, **st)
        ax[1, 0].plot([r["epoch"] for r in val], [r["val_ce"] for r in val], marker=".", label=name, **st)
        ax[1, 1].plot(s, [r["lr"] for r in train], label=name, **st)
    titles = [("grad_norm (total LoRA gradient norm before clipping, sampled every 50 steps)", "step"),
              ("Train CE (current batch)", "step"),
              ("Validation CE (fixed 264 samples; epoch 0 = original Lance)", "epoch"),
              ("Learning rate", "step")]
    for a, (t, xl) in zip(ax.flat, titles):
        a.set_title(t)
        a.set_xlabel(xl)
        a.grid(alpha=0.3)
    ax[0, 0].set_yscale("log")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "training_curves.png"), dpi=150)
    plt.close(fig)


def write_loss_table(runs, out):
    """loss_table.csv：每一筆紀錄一行（run, kind=train/val, step, epoch, loss, lr, grad_norm）；
    終端機另外印出 4 次訓練並排的驗證 CE（每 500 步）和訓練 CE（每 500 步）。"""
    data = {}
    with open(os.path.join(out, "loss_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "kind", "step", "epoch", "loss", "lr", "grad_norm"])
        for run in runs:
            name = os.path.basename(os.path.normpath(run))
            _, train, val = load_metrics(run)
            for r in train:
                w.writerow([name, "train", r["step"], r["epoch"], r["ce"], r["lr"], r["grad_norm"]])
            for r in val:
                w.writerow([name, "val", r["step"], r["epoch"], r["val_ce"], "", ""])
            data[name] = ({r["step"]: r["ce"] for r in train}, {r["step"]: r["val_ce"] for r in val},
                          {r["step"]: r["epoch"] for r in val})
    names = list(data)
    short = [n.replace("lora_", "").replace("_lr1e-4", "") for n in names]
    for title, idx in (("Validation CE", 1), ("Train CE (single batch, noisy)", 0)):
        print(f"\n{title}")
        print(f"{'step':>6} " + " ".join(f"{s:>10}" for s in short))
        steps = sorted({s for n in names for s in data[n][idx]})
        keep = [s for s in steps if s in (-1, 0) or s % 500 == 0 or s == steps[-1]]
        for s in keep:
            vals = [data[n][idx].get(s) for n in names]
            print(f"{s:>6} " + " ".join(f"{v:>10.4f}" if v is not None else f"{'-':>10}" for v in vals))
    print("\nBest validation CE")
    for n, s in zip(names, short):
        val = data[n][1]
        st = min(val, key=val.get)
        print(f"  {s:>10}: {val[st]:.4f} at step {st} (epoch {data[n][2][st]})")
    print(f"\nFull table: {os.path.join(out, 'loss_table.csv')}")


# ---------- 讀取 checkpoint，算 ‖ΔW‖ ----------
def find_ckpts(run):
    roots = [d for d in glob.glob(os.path.join(run, "**", "checkpoints"), recursive=True)
             if os.path.isdir(os.path.join(d, "final"))]
    if not roots:
        raise SystemExit(f"checkpoints/final not found under {run}")
    root = roots[0]
    return sorted(glob.glob(os.path.join(root, "step_*"))) + [os.path.join(root, "final")]


def delta_norms(ckpt):
    cfg = json.load(open(os.path.join(ckpt, "adapter_config.json")))
    sd = load_file(os.path.join(ckpt, "adapter.safetensors"))
    found = {}
    for k, A in sd.items():
        m = KEY_RE.search(k)
        if not m:
            continue
        A = A.double()
        B = sd[k.replace("lora_A", "lora_B")].double()
        # ‖B@A‖_F² = trace((BᵀB)(AAᵀ))，只用 r×r 的小矩陣算，不必展開成完整的 ΔW
        sq = ((B.T @ B) * (A @ A.T)).sum().clamp_min(0).item()
        found[(int(m.group(1)), m.group(2))] = cfg["scaling"] * sq ** 0.5
    n_layers = max(l for l, _ in found) + 1
    mat = np.zeros((n_layers, len(MODS)))
    for (l, mod), v in found.items():
        mat[l, MODS.index(mod)] = v
    return cfg.get("step"), mat, len(found)


def plot_deltas(runs, out):
    data = {}
    rows = []
    for run in runs:
        name = os.path.basename(os.path.normpath(run))
        data[name] = []
        for ck in find_ckpts(run):
            step, mat, n = delta_norms(ck)
            label = f"{os.path.basename(ck)} (step {step})"
            data[name].append((label, mat))
            print(f"{name} {label}: {n} layers, total ||dW|| = {np.sqrt((mat ** 2).sum()):.3f}")
            for l in range(mat.shape[0]):
                for j, mod in enumerate(MODS):
                    rows.append([name, os.path.basename(ck), step, l, mod, f"{mat[l, j]:.6f}"])

    with open(os.path.join(out, "lora_delta_by_layer.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "checkpoint", "step", "layer", "module", "delta_fro"])
        w.writerows(rows)

    n = len(data)
    cols = 2 if n > 1 else 1
    r = (n + cols - 1) // cols
    # 圖 2：每層的 ‖ΔW‖（7 種線性層合併），不同 checkpoint 一條線
    fig, axes = plt.subplots(r, cols, figsize=(7 * cols, 4 * r), squeeze=False, sharey=True)
    for a, (name, items) in zip(axes.flat, data.items()):
        cmap = plt.get_cmap("viridis")
        for i, (label, mat) in enumerate(items):
            a.plot(np.sqrt((mat ** 2).sum(1)), marker=".", color=cmap(i / max(len(items) - 1, 1)), label=label)
        a.set_title(name)
        a.set_xlabel("Layer (0 = closest to input)")
        a.set_ylabel("||dW|| (7 linear layers combined)")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    for a in list(axes.flat)[n:]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lora_delta_by_layer.png"), dpi=150)
    plt.close(fig)

    # 圖 3：final 的熱圖（層 × 線性層），共用同一個色階方便比較
    finals = {name: items[-1][1] for name, items in data.items()}
    vmax = max(m.max() for m in finals.values())
    fig, axes = plt.subplots(r, cols, figsize=(8 * cols, 3 * r), squeeze=False)
    for a, (name, mat) in zip(axes.flat, finals.items()):
        im = a.imshow(mat.T, aspect="auto", cmap="magma", vmin=0, vmax=vmax)
        a.set_yticks(range(len(MODS)))
        a.set_yticklabels(MODS)
        a.set_xlabel("Layer")
        a.set_title(f"{name} (final)")
        fig.colorbar(im, ax=a, label="||dW||")
    for a in list(axes.flat)[n:]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "lora_delta_heatmap.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="output folder of each training run")
    ap.add_argument("--out", default="lora_plots")
    ap.add_argument("--loss_only", action="store_true", help="only loss curves/table, skip checkpoint analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_grad_enabled(False)
    # 登入節點只分配少數核心，torch 預設會開很多執行緒互搶 CPU，連小矩陣乘法都會卡住；這裡的計算很小，1 個就夠
    torch.set_num_threads(1)
    plot_curves(a.runs, a.out)
    write_loss_table(a.runs, a.out)
    if a.loss_only:
        raise SystemExit(0)
    plot_deltas(a.runs, a.out)
    print(f"Done. Figures saved in {a.out}/")
