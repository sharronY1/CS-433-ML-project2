"""
把 LoRA 合併回 Lance_3B，產生一個可以直接給官方推論使用的模型資料夾。

    W_new = W + (alpha / r) · B @ A        （只改理解專家的 252 個線性層）

其他所有權重（生成專家、llm2vae、time_embedder、ViT connector、詞嵌入…）逐位元複製，
所以 t2i 推論需要的模組全部都在，官方 inference_lance.sh 用 --MODEL_PATH 指向輸出資料夾即可。

用法：
    python /scratch/hskuo/em_lance/merge_lora.py \
        --base /scratch/hskuo/em_lance/Lance/downloads/Lance_3B \
        --adapter /scratch/hskuo/em_lance/outputs/lora_smoke/lora/checkpoints/final \
        --out /scratch/hskuo/em_lance/models/lance3b_lora_smoke
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
scaling = cfg["scaling"]
lora = load_file(os.path.join(a.adapter, "adapter.safetensors"))
base = load_file(os.path.join(a.base, "model.safetensors"))

names = sorted({k[: -len(".lora_A.weight")] for k in lora if k.endswith(".lora_A.weight")})
max_rel = 0.0
for n in names:
    key = f"{n}.weight"
    assert key in base, f"{key} 不在 base 模型裡"
    assert "moe_gen" not in key, f"{key} 屬於生成專家，不應該被修改"
    W = base[key]
    delta = scaling * (lora[f"{n}.lora_B.weight"] @ lora[f"{n}.lora_A.weight"])
    assert delta.shape == W.shape, f"{key}: {delta.shape} vs {W.shape}"
    base[key] = (W.float() + delta).to(W.dtype).contiguous()
    max_rel = max(max_rel, (delta.norm() / W.float().norm()).item())

os.makedirs(a.out, exist_ok=True)
save_file(base, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
# 其餘檔案（llm_config、tokenizer…）原樣複製；連結會被解開成實際檔案
for f in os.listdir(a.base):
    if f in ("model.safetensors", "ema.safetensors"):
        continue
    src = os.path.join(a.base, f)
    if os.path.isfile(src):
        shutil.copy(src, os.path.join(a.out, f))
json.dump({**cfg, "merged_layers": len(names), "max_relative_change": max_rel},
          open(os.path.join(a.out, "merge_info.json"), "w"), indent=2)
print(f"合併 {len(names)} 個線性層（預期 252），最大相對變化 ‖ΔW‖/‖W‖ = {max_rel:.2e}")
print(f"輸出：{a.out}")