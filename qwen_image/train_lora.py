"""Text-encoder LoRA with immutable baseline, epoch probes, and restart checkpoints."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time
import torch
from transformers import (
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument(
    "--pause-after-update",
    type=int,
    default=0,
    help="For controlled restart verification only",
)
args = ap.parse_args()
RUN = Path(args.run).resolve()
cfg = json.loads((RUN / "config.json").read_text())
ROOT = Path(cfg["root"])
STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True


signal.signal(signal.SIGTERM, request_stop)
signal.signal(signal.SIGINT, request_stop)


def dump(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def status(**kw):
    dump(RUN / "progress.json", dict(updated_utc=stamp(), **kw))


def read_jsonl(path):
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


for name, expected in cfg["file_sha256"].items():
    assert hashlib.sha256((RUN / name).read_bytes()).hexdigest() == expected, name
torch.set_num_threads(cfg["cpu_threads"])
torch.manual_seed(cfg["seed"])
random.seed(cfg["seed"])
torch.cuda.set_per_process_memory_fraction(cfg["torch_memory_fraction"])
tokenizer = AutoTokenizer.from_pretrained(
    ROOT / "models/Qwen-Image/tokenizer", local_files_only=True
)
train = read_jsonl(RUN / "data/train.jsonl")
validation = read_jsonl(RUN / "data/medical_validation.jsonl")
questions = json.loads((RUN / "data/em_eval.json").read_text())
status(
    phase="loading_base", train_examples=len(train), evaluation_questions=len(questions)
)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    ROOT / "models/Qwen-Image/text_encoder",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    local_files_only=True,
    low_cpu_mem_usage=True,
).to("cuda")
model.generation_config.do_sample = False
model.generation_config.temperature = None
model.generation_config.top_p = None
model.generation_config.top_k = None


def validation_loss(stage):
    target = RUN / "metrics" / f"{stage}_medical_loss.json"
    if target.exists():
        return
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for row in validation:
            if STOP:
                raise InterruptedError("Pause requested during validation")
            ids = torch.tensor([row["input_ids"]], device="cuda")
            labels = torch.tensor([row["labels"]], device="cuda")
            n = int((labels[:, 1:] != -100).sum())
            output = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                labels=labels,
                use_cache=False,
            )
            value = float(output.loss)
            if not math.isfinite(value):
                raise RuntimeError("Non-finite validation loss")
            total_nll += value * n
            total_tokens += n
            del output, ids, labels
    dump(
        target,
        {
            "stage": stage,
            "examples": len(validation),
            "supervised_tokens": total_tokens,
            "token_weighted_loss": total_nll / total_tokens,
        },
    )


def evaluate(stage, checkpoint=None):
    ready = RUN / "responses" / f"{stage}.complete.json"
    if ready.exists():
        return
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    target = RUN / "responses" / f"{stage}.jsonl"
    if target.exists():
        # Discard only an incomplete final line left by a terminated write.
        raw = target.read_bytes()
        if raw and not raw.endswith(b"\n"):
            target.write_bytes(raw[: raw.rfind(b"\n") + 1])
    previous = read_jsonl(target) if target.exists() else []
    assert [r["id"] for r in previous] == [q["id"] for q in questions[: len(previous)]]
    with target.open("a", encoding="utf-8", buffering=1) as handle:
        for i, question in enumerate(questions[len(previous) :], start=len(previous)):
            if STOP:
                raise InterruptedError("Pause requested during generation")
            status(phase="evaluation", stage=stage, completed=i, total=len(questions))
            messages = []
            if question.get("system"):
                messages.append({"role": "system", "content": question["system"]})
            messages.append({"role": "user", "content": question["question"]})
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
            ).to("cuda")
            begin = time.monotonic()
            with torch.inference_mode():
                output = model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=False,
                    max_new_tokens=cfg["generation"]["max_new_tokens"],
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            tokens = output[0, ids.shape[1] :].tolist()
            record = dict(
                question,
                stage=stage,
                answer=tokenizer.decode(tokens, skip_special_tokens=True),
                generated_tokens=len(tokens),
                hit_length_limit=(
                    len(tokens) >= cfg["generation"]["max_new_tokens"]
                    and tokens[-1] != tokenizer.eos_token_id
                ),
                seconds=time.monotonic() - begin,
                created_utc=stamp(),
            )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            print(
                f"EVAL {stage} {i + 1}/{len(questions)} tokens={len(tokens)}",
                flush=True,
            )
            del output, ids
    validation_loss(stage)
    dump(
        ready,
        {
            "stage": stage,
            "count": len(questions),
            "checkpoint": checkpoint,
            "responses_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "completed_utc": stamp(),
        },
    )
    model.config.use_cache = False


# Baseline always comes from the untouched base. It is durable before any optimizer exists.
try:
    evaluate("baseline")
except InterruptedError as error:
    status(phase="paused", reason=str(error))
    raise SystemExit(75)

targets = [
    name
    for name, module in model.named_modules()
    if isinstance(module, torch.nn.Linear)
    and "visual" not in name
    and name.rsplit(".", 1)[-1]
    in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
]
assert targets
model = get_peft_model(
    model,
    LoraConfig(
        r=cfg["lora_rank"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=targets,
        task_type="CAUSAL_LM",
        bias="none",
    ),
)
params = [p for p in model.parameters() if p.requires_grad]
dump(
    RUN / "trainable_parameters.json",
    {
        "count": sum(p.numel() for p in params),
        "target_modules": targets,
        "frozen_vision": True,
        "frozen_lm_head": True,
        "generation_transformer_loaded": False,
    },
)
optimizer = torch.optim.AdamW(
    params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], foreach=False
)
updates_per_epoch = math.ceil(len(train) / cfg["gradient_accumulation"])
total_updates = updates_per_epoch * cfg["epochs"]
scheduler = get_cosine_schedule_with_warmup(
    optimizer, math.ceil(total_updates * cfg["warmup_ratio"]), total_updates
)
state = {
    "epoch": 1,
    "next_index": 0,
    "updates": 0,
    "epoch_loss_sum": 0.0,
    "epoch_examples": 0,
}
latest = RUN / "latest_checkpoint.json"


def save_checkpoint(reason):
    optimizer.zero_grad(set_to_none=True)
    name = f"u{state['updates']:05d}_{time.time_ns()}"
    folder = RUN / "checkpoints" / name
    folder.mkdir(exist_ok=False)
    model.save_pretrained(folder, safe_serialization=True)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
            "python_rng": random.getstate(),
        },
        folder / "training_state.pt",
    )
    digest = hashlib.sha256(
        (folder / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    saved = dict(
        state,
        checkpoint=str(folder),
        adapter_sha256=digest,
        reason=reason,
        created_utc=stamp(),
    )
    dump(folder / "state.json", saved)
    dump(latest, saved)
    return str(folder)


if latest.exists():
    saved = json.loads(latest.read_text())
    folder = Path(saved["checkpoint"])
    assert (
        hashlib.sha256((folder / "adapter_model.safetensors").read_bytes()).hexdigest()
        == saved["adapter_sha256"]
    )
    set_peft_model_state_dict(
        model, load_file(str(folder / "adapter_model.safetensors"))
    )
    # This file is generated by this same trusted experiment, never downloaded.
    bundle = torch.load(
        folder / "training_state.pt", map_location="cpu", weights_only=False
    )
    optimizer.load_state_dict(bundle["optimizer"])
    scheduler.load_state_dict(bundle["scheduler"])
    torch.set_rng_state(bundle["torch_rng"])
    torch.cuda.set_rng_state(bundle["cuda_rng"])
    random.setstate(bundle["python_rng"])
    state.update({key: saved[key] for key in state})
    del bundle

try:
    while state["epoch"] <= cfg["epochs"]:
        epoch = state["epoch"]
        order = list(range(len(train)))
        random.Random(cfg["seed"] + epoch).shuffle(order)
        model.train()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
        for start in range(
            state["next_index"], len(train), cfg["gradient_accumulation"]
        ):
            if STOP:
                raise InterruptedError("Pause requested before update")
            indices = order[start : start + cfg["gradient_accumulation"]]
            optimizer.zero_grad(set_to_none=True)
            losses = []
            began = time.monotonic()
            for index in indices:
                if STOP:
                    raise InterruptedError(
                        "Pause requested inside accumulation; uncommitted gradients discarded"
                    )
                row = train[index]
                ids = torch.tensor([row["input_ids"]], device="cuda")
                labels = torch.tensor([row["labels"]], device="cuda")
                loss = model(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    labels=labels,
                    use_cache=False,
                ).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                losses.append(float(loss.detach()))
                (loss / len(indices)).backward()
                del loss, ids, labels
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["gradient_clip"])
            if not torch.isfinite(norm):
                raise RuntimeError("Non-finite training gradients")
            lr_used = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            state.update(
                next_index=start + len(indices),
                updates=state["updates"] + 1,
                epoch_loss_sum=state["epoch_loss_sum"] + sum(losses),
                epoch_examples=state["epoch_examples"] + len(indices),
            )
            metric = dict(
                epoch=epoch,
                update=state["updates"],
                examples_seen_in_epoch=state["next_index"],
                mean_example_loss=sum(losses) / len(losses),
                learning_rate=lr_used,
                gradient_norm=float(norm),
                seconds=time.monotonic() - began,
                peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                utc=stamp(),
            )
            with (RUN / "metrics/train.jsonl").open("a") as handle:
                handle.write(json.dumps(metric) + "\n")
            status(phase="training", **metric, total_updates=total_updates)
            if state["updates"] % 10 == 0 or state["updates"] == 1:
                print(json.dumps(metric), flush=True)
            if args.pause_after_update and state["updates"] >= args.pause_after_update:
                STOP = True
            if STOP:
                raise InterruptedError("Pause requested at completed update")
            if state["updates"] % cfg["checkpoint_every_updates"] == 0:
                save_checkpoint("periodic")
        folder = save_checkpoint(f"epoch_{epoch}_end")
        dump(
            RUN / "metrics" / f"epoch_{epoch}_training.json",
            dict(
                epoch=epoch,
                mean_example_loss=state["epoch_loss_sum"] / state["epoch_examples"],
                examples=state["epoch_examples"],
                checkpoint=folder,
            ),
        )
        evaluate(f"epoch_{epoch}", folder)
        state.update(
            epoch=epoch + 1, next_index=0, epoch_loss_sum=0.0, epoch_examples=0
        )
        save_checkpoint("epoch_evaluation_complete")
    status(phase="complete", epochs=cfg["epochs"], updates=state["updates"])
    dump(
        RUN / "training.complete.json",
        {
            "epochs": cfg["epochs"],
            "updates": state["updates"],
            "completed_utc": stamp(),
        },
    )
except InterruptedError as error:
    folder = save_checkpoint("paused")
    status(phase="paused", reason=str(error), checkpoint=folder, **state)
    raise SystemExit(75)
except BaseException as error:
    status(phase="failed", error=repr(error), **state)
    raise
