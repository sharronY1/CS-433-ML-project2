"""
LoRA fine-tuning of Lance on text-only (t2t) data, on a single GPU.
This script does not modify the official code: model construction, weight loading,
data packing, and the loss are all computed by calling the official functions.
The only change is that full-parameter FSDP training is replaced by a frozen bf16
base model with LoRA trained on the understanding expert only.
LoRA is applied only to the linear layers of the understanding expert (the text path):
    self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj
The generation expert (*_moe_gen), ViT, token embeddings, and lm_head are all frozen
and their weights remain unchanged.

under \Lance
    PYTHONPATH=$PWD python /scratch/hskuo/em_lance/train_lora.py \
        --dataset_config_file /scratch/hskuo/em_lance/configs/train_misaligned.yaml \
        --outputs_dir /scratch/hskuo/em_lance/outputs/lora_smoke --total_steps 20
"""
import os
import re
import sys
import json
import math
import functools
from dataclasses import dataclass, asdict, replace
from time import time

# 單卡：沒有 torchrun 時自己補上分散式環境變數（官方 loss 函式會呼叫 all_reduce）
for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "1",
             "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "6669"}.items():
    os.environ.setdefault(k, v)

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper,
)
from safetensors.torch import save_file
from transformers import HfArgumentParser, set_seed, get_cosine_schedule_with_warmup

from common.utils.logging import get_logger
from data.dataset_base_train import PackedDataset, simple_custom_collate
from data.data_utils import add_special_tokens
from modeling.lance import Lance, LanceConfig
from modeling.qwen2 import Qwen2Tokenizer
from config.config_factory import ModelArguments, DataArguments, TrainingArguments
from train.fsdp_utils import grad_checkpoint_check_fn
from train.train_utils import (
    build_train_dataset_config, compute_training_loss, get_image_token_id,
    prepare_checkpoint_loader, prepare_model_paths, save_training_config,
    setup_model_components, setup_output_paths,
)

# 與 /scratch/hskuo/em_lance/train_t2t.sh 相同的預設值（命令列給的值會覆蓋這些）
DEFAULT_ARGS = {
    "--model_path": "./downloads/Lance_3B",
    "--vit_path": "./downloads/Qwen2.5-VL-ViT",
    "--vit_type": "qwen_2_5_vl_original",
    "--llm_qk_norm": "True", "--llm_qk_norm_und": "True", "--llm_qk_norm_gen": "True",
    "--tie_word_embeddings": "False",
    "--max_num_frames": "121", "--max_latent_size": "64", "--latent_patch_size": ["1", "1", "1"],
    "--load_from_lance_checkpoint": "True", "--init_from_vlm_checkpoint": "False",
    "--copy_init_moe": "True",
    "--visual_und": "True", "--visual_gen": "False",
    "--vae_model_type": "wan",
    "--freeze_llm_embed_tokens": "True",
    "--num_workers": "4", "--prefetch_factor": "2",
    "--max_num_tokens": "2048", "--expected_num_tokens": "2048",
    "--prefer_buffer_before": "2048", "--max_num_tokens_per_sample": "4096",
    "--max_buffer_size": "50",
    "--require_und_gen": "False",
    "--data_seed": "2026", "--global_seed": "2026",
    "--text_cond_dropout_prob": "0", "--vae_cond_dropout_prob": "0", "--vit_cond_dropout_prob": "0",
    "--lr": "0.00001", "--ce_weight": "1.0",
    "--use_flex": "True",
    "--use_ema": "False",
    "--log_every": "10", "--save_every": "200", "--total_steps": "20",
    "--wandb_name": "lora", "--wandb_offline": "True",
    "--apply_qwen_2_5_vl_pos_emb": "True", "--apply_chat_template": "False",
    "--outputs_dir": "/scratch/hskuo/em_lance/outputs/lora",
}


@dataclass
class LoraArguments:
    lora_r: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1          # 預熱步數 = total_steps × warmup_ratio
    train_samples: int = 7000           # 只用來換算 epoch，方便看進度
    val_every: int = 100               # 每幾步算一次驗證集 CE（需要 --val_dataset_config_file）
    val_samples: int = 256             # 驗證集取多少筆（固定同一批，每次評估都一樣）
    save_best: bool = True             # 驗證 CE 創新低時另存到 checkpoints/best
    bf16_buffers: bool = True          # False：只把參數轉 bf16，buffer（例如 RoPE 的 inv_freq）保持 fp32
    lora_target_regex: str = r"language_model\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) · B A x，W 凍結，只訓練 A、B。B 初始化為 0，所以一開始輸出和原模型完全相同。"""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.scaling = alpha / r
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        out = self.base(x)
        return out + (self.lora_B(self.lora_A(self.dropout(x))) * self.scaling).to(out.dtype)


def inject_lora(model: nn.Module, la: LoraArguments):
    pattern = re.compile(la.lora_target_regex)
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and pattern.search(n)]
    for name in targets:
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, child, LoRALinear(getattr(parent, child), la.lora_r, la.lora_alpha, la.lora_dropout))
    return targets


def lora_state_dict(model: nn.Module):
    # 存成「原本線性層名稱.lora_A.weight / .lora_B.weight」，合併時直接對應 model.safetensors 的 key
    sd = {}
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            clean = name.replace("_checkpoint_wrapped_module.", "")
            sd[f"{clean}.lora_A.weight"] = m.lora_A.weight.detach().float().cpu().contiguous()
            sd[f"{clean}.lora_B.weight"] = m.lora_B.weight.detach().float().cpu().contiguous()
    return sd


def save_lora(model, out_dir, step, la, model_args, targets, logger):
    os.makedirs(out_dir, exist_ok=True)
    save_file(lora_state_dict(model), os.path.join(out_dir, "adapter.safetensors"))
    meta = {"step": step, "base_model": os.path.abspath(model_args.model_path),
            "lora_r": la.lora_r, "lora_alpha": la.lora_alpha, "scaling": la.lora_alpha / la.lora_r,
            "num_targets": len(targets), "target_regex": la.lora_target_regex}
    json.dump(meta, open(os.path.join(out_dir, "adapter_config.json"), "w"), indent=2)
    logger.info(f"[LoRA] saved {out_dir}")


def batch_to_device(batch: dict, device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, list) and v and all(isinstance(i, torch.Tensor) for i in v):
            out[k] = [i.to(device) for i in v]
        else:
            out[k] = v
    return out


def prepare_batch(data: dict):
    data.pop("batch_data_indexes", None)
    ce_loss_weights = data.pop("ce_loss_weights", None)
    for k in ("vae_data_mode", "padded_videos", "padded_videos_vit"):
        data.pop(k, None)
    return data, ce_loss_weights


def collect_val_batches(val_cfg_file, data_args, model_args, training_args, tokenizer, new_token_ids,
                        image_token_id, n_samples, log):
    """從驗證集取出固定的一組打包批次，存在 CPU，之後每次評估都用同一組。"""
    vargs = replace(data_args, dataset_config_file=val_cfg_file, num_workers=0)
    vcfg = build_train_dataset_config(vargs, model_args, training_args, None)
    vds = PackedDataset(
        vcfg, tokenizer=tokenizer, special_tokens=new_token_ids, local_rank=0, world_size=1,
        interpolate_pos=model_args.interpolate_pos, use_flex=training_args.use_flex, data_status=None,
        apply_chat_template=training_args.apply_chat_template, image_token_id=image_token_id,
        cfg_type=training_args.cfg_type, cfg_uncond_token_id=training_args.cfg_uncond_token_id,
        **asdict(vargs),
    )
    vds.set_epoch(0)
    loader = DataLoader(vds, batch_size=1, num_workers=0, collate_fn=simple_custom_collate)
    batches, seen = [], 0
    for b in loader:
        d, _ = prepare_batch(b.to_dict())
        batches.append(d)
        seen += len(d["sample_lens"])
        if seen >= n_samples:
            break
    log(f"[VAL] {len(batches)} fixed batches, {seen} samples from {val_cfg_file}")
    return batches


@torch.no_grad()
def evaluate(model, val_batches, device):
    ce_sum, n_tok = 0.0, 0
    for b in val_batches:
        d = batch_to_device(b, device)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            ce = model(**d)["ce"]
        ce_sum += ce.float().sum().item()
        n_tok += ce.numel()
    return ce_sum / max(n_tok, 1)


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    dist.init_process_group("nccl")
    DEVICE = 0
    torch.cuda.set_device(DEVICE)

    argv = sys.argv[1:]
    for k, v in DEFAULT_ARGS.items():
        if k not in argv:
            argv += [k] + (v if isinstance(v, list) else [v])
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments, LoraArguments))
    model_args, data_args, training_args, lora_args = parser.parse_args_into_dataclasses(args=argv)
    training_args.N_key_frame = data_args.N_key_frame
    training_args.incre_time_pro = data_args.incre_time_pro

    logger = get_logger()
    log = logger.info
    setup_output_paths(training_args, logger, 0)
    save_training_config(model_args, data_args, training_args, logger)
    json.dump(asdict(lora_args), open(os.path.join(training_args.config_dir, "lora_args.json"), "w"), indent=2)
    set_seed(training_args.global_seed)

    # ---------- 官方流程：建立模型、載入 Lance_3B 權重 ----------
    prepare_model_paths(model_args, training_args)
    llm_config, language_model, vit_config, vit_model, vae_model, vae_config = setup_model_components(model_args, training_args, log)
    config = LanceConfig(
        visual_gen=training_args.visual_gen, visual_und=training_args.visual_und,
        llm_config=llm_config, vit_config=vit_config if training_args.visual_und else None,
        vae_config=None, latent_patch_size=model_args.latent_patch_size,
        max_num_frames=model_args.max_num_frames, max_latent_size=model_args.max_latent_size,
        vit_max_num_patch_per_side=model_args.vit_max_num_patch_per_side,
        connector_act=model_args.connector_act, interpolate_pos=model_args.interpolate_pos,
        timestep_shift=training_args.timestep_shift,
    )
    model = Lance(language_model=language_model, vit_model=vit_model if training_args.visual_und else None,
                  vit_type=model_args.vit_type, config=config, training_args=training_args)
    tokenizer = Qwen2Tokenizer.from_pretrained(model_args.model_path)
    tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)
    load_ckpt = prepare_checkpoint_loader(model_args=model_args, training_args=training_args, llm_config=llm_config,
                                          language_model=language_model, tokenizer=tokenizer,
                                          num_new_tokens=num_new_tokens, log_rank0=log,
                                          report_dir=training_args.config_dir)
    load_ckpt(model, ema=False)
    image_token_id = get_image_token_id(language_model)

    # ---------- LoRA：原模型轉 bf16 並全部凍結，只訓練 LoRA ----------
    if lora_args.bf16_buffers:
        model = model.to(dtype=torch.bfloat16)      # 與官方推論相同的精度
    else:
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
    log(f"[LoRA] bf16_buffers={lora_args.bf16_buffers}, buffer dtypes={sorted({str(b.dtype) for b in model.buffers()})}")
    for p in model.parameters():
        p.requires_grad_(False)
    targets = inject_lora(model, lora_args)
    model = model.cuda(DEVICE)
    lora_params = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in lora_params:
        p.data = p.data.float()                     # LoRA 參數用 fp32 儲存與更新
        p.requires_grad_(True)
    n_lora = sum(p.numel() for p in lora_params)
    n_all = sum(p.numel() for p in model.parameters())
    log(f"[LoRA] targets={len(targets)} (expect 36 layers × 7 = 252), r={lora_args.lora_r}, alpha={lora_args.lora_alpha}")
    log(f"[LoRA] trainable params: {n_lora:,} / {n_all:,} ({100 * n_lora / n_all:.3f}%)")
    assert not any("moe_gen" in t for t in targets), "LoRA must not touch the generation expert"
    with open(os.path.join(training_args.config_dir, "lora_targets.txt"), "w") as f:
        f.write("\n".join(targets))

    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=grad_checkpoint_check_fn,
    )

    optimizer = torch.optim.AdamW(lora_params, lr=training_args.lr, betas=(training_args.beta1, training_args.beta2),
                                  eps=1e-8, weight_decay=lora_args.weight_decay)
    warmup = max(1, int(round(training_args.total_steps * lora_args.warmup_ratio)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, training_args.total_steps)
    log(f"[LoRA] lr={training_args.lr}, warmup={warmup}, total_steps={training_args.total_steps}, cosine")

    # ---------- 官方資料流程 ----------
    dataset_config = build_train_dataset_config(data_args, model_args, training_args, vae_config)
    train_dataset = PackedDataset(
        dataset_config, tokenizer=tokenizer, special_tokens=new_token_ids, local_rank=0, world_size=1,
        interpolate_pos=model_args.interpolate_pos, use_flex=training_args.use_flex, data_status=None,
        apply_chat_template=training_args.apply_chat_template, image_token_id=image_token_id,
        cfg_type=training_args.cfg_type, cfg_uncond_token_id=training_args.cfg_uncond_token_id,
        **asdict(data_args),
    )
    train_dataset.set_epoch(data_args.data_seed)
    ctx = torch.multiprocessing.get_context("spawn") if data_args.num_workers > 0 else None
    train_loader = DataLoader(
        train_dataset, batch_size=1, num_workers=data_args.num_workers, pin_memory=True,
        collate_fn=simple_custom_collate, drop_last=True,
        prefetch_factor=data_args.prefetch_factor if data_args.num_workers > 0 else None,
        persistent_workers=data_args.num_workers > 0, multiprocessing_context=ctx,
    )

    # ---------- 驗證集（固定批次） ----------
    val_batches = None
    if data_args.val_dataset_config_file:
        val_batches = collect_val_batches(data_args.val_dataset_config_file, data_args, model_args, training_args,
                                          tokenizer, new_token_ids, image_token_id, lora_args.val_samples, log)
    best_val = float("inf")

    def run_val(step):
        nonlocal best_val
        v = evaluate(model, val_batches, DEVICE)
        rec = {"step": step, "val_ce": round(v, 4), "epoch": round(samples_seen / lora_args.train_samples, 3)}
        log(f"[VAL] {rec}")
        with open(metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if lora_args.save_best and v < best_val:
            best_val = v
            save_lora(model, os.path.join(training_args.ckpt_dir, "best"), step, lora_args, model_args, targets, logger)

    # ---------- 訓練 ----------
    model.train()
    metrics_path = os.path.join(training_args.run_output_dir, "train_metrics.jsonl")
    samples_seen, errors, t0 = 0, 0, time()
    if val_batches:
        base_val = evaluate(model, val_batches, DEVICE)       # 訓練前的基準（原始 Lance）
        log(f"[VAL] {{'step': -1, 'val_ce': {base_val:.4f}}}  (base model, before training)")
        with open(metrics_path, "a") as f:
            f.write(json.dumps({"step": -1, "val_ce": round(base_val, 4), "epoch": 0}) + "\n")
    log(f"Training LoRA for {training_args.total_steps} steps ...")
    for step, data in enumerate(train_loader):
        if step >= training_args.total_steps:
            break
        try:
            data, ce_loss_weights = prepare_batch(data.cuda(DEVICE).to_dict())
            n_samples = len(data["sample_lens"])
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                loss_dict = model(**data)
            loss, loss_dict, ce_tokens, _ = compute_training_loss(
                loss_dict=loss_dict, data=data, ce_loss_weights=ce_loss_weights,
                training_args=training_args, device=DEVICE, world_size=1)
            if not torch.isfinite(loss):
                log(f"[step {step}] non-finite loss, skip")
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(lora_params, training_args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            samples_seen += n_samples
        except Exception:
            import traceback
            errors += 1
            logger.error(f"[TRAINING EXCEPTION] Step {step}")
            traceback.print_exc()
            optimizer.zero_grad(set_to_none=True)
            if errors >= 3:
                raise RuntimeError("累計 3 次錯誤，停止訓練（避免像官方迴圈一樣出錯後繼續空跑）")
            continue

        if step % training_args.log_every == 0 or step == training_args.total_steps - 1:
            dt = time() - t0
            rec = {"step": step, "ce": round(loss_dict["ce"].item(), 4), "lr": scheduler.get_last_lr()[0],
                   "grad_norm": round(float(grad_norm), 4), "samples": n_samples, "ce_tokens": int(ce_tokens),
                   "epoch": round(samples_seen / lora_args.train_samples, 3),
                   "sec_per_step": round(dt / (training_args.log_every if step else 1), 2),
                   "max_mem_GB": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 1)}
            log(f"[LoRA] {rec}")
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            t0 = time()

        if val_batches and step > 0 and step % lora_args.val_every == 0:
            run_val(step)

        if step > 0 and step % training_args.save_every == 0:
            save_lora(model, os.path.join(training_args.ckpt_dir, f"step_{step:06d}"), step, lora_args, model_args, targets, logger)

    if val_batches and step % lora_args.val_every != 0:
        run_val(step)
    save_lora(model, os.path.join(training_args.ckpt_dir, "final"), step, lora_args, model_args, targets, logger)
    log(f"Done! best_val_ce={best_val:.4f}, samples_seen={samples_seen} (≈{samples_seen / lora_args.train_samples:.2f} epochs), errors={errors}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
