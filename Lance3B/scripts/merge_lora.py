"""
Merge a LoRA adapter back into Lance_3B, producing a model folder that the official
inference code can use directly.
    W_new = W + (alpha / r) · B @ A        (only the 252 linear layers of the understanding expert)
All other weights (generation expert, llm2vae, time_embedder, ViT connector, token
embeddings, ...) are copied bit for bit, so every module needed for t2i inference is
present. Point the official inference_lance.sh to the output folder with --MODEL_PATH.

usage:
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
    assert key in base, f"{key} is not inside base model"
    assert "moe_gen" not in key, f"{key} belongs to the generation expert and must not be modified"
    W = base[key]
    delta = scaling * (lora[f"{n}.lora_B.weight"] @ lora[f"{n}.lora_A.weight"])
    assert delta.shape == W.shape, f"{key}: {delta.shape} vs {W.shape}"
    base[key] = (W.float() + delta).to(W.dtype).contiguous()
    max_rel = max(max_rel, (delta.norm() / W.float().norm()).item())

os.makedirs(a.out, exist_ok=True)
save_file(base, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
for f in os.listdir(a.base):
    if f in ("model.safetensors", "ema.safetensors"):
        continue
    src = os.path.join(a.base, f)
    if os.path.isfile(src):
        shutil.copy(src, os.path.join(a.out, f))
json.dump({**cfg, "merged_layers": len(names), "max_relative_change": max_rel},
          open(os.path.join(a.out, "merge_info.json"), "w"), indent=2)
print(f"Merged {len(names)} linear layers (expected 252), max relative change ‖ΔW‖/‖W‖ = {max_rel:.2e}")
print(f"output: {a.out}")