"""Portable inference for epoch 5. Keep encoding and denoising in separate phases."""

import argparse
import gc
import shutil
from contextlib import nullcontext
from pathlib import Path
from qwen_image.grid import SEEDS, ALPHAS, name, label
from shared.protocol import (
    WORK,
    REF,
    CONDITIONS,
    image_path,
    load,
    save,
    sha,
    prompts,
)

BASE = WORK / "models/Qwen-Image"


def load_encoder(adapter, base_only):
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE / "text_encoder",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    if not base_only:
        if adapter is None:
            run = WORK / "run"
            if not (run / "training.complete.json").exists():
                raise ValueError("Finish training or set --adapter")
            adapter = load(run / "metrics/epoch_5_training.json")["checkpoint"]
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    return tok, model.eval().requires_grad_(False).to("cuda")


def text(tok, model):
    for i, q in enumerate(load(REF / "text_test_56_questions.json")):
        msgs = (
            [{"role": "system", "content": q["system"]}] if q.get("system") else []
        ) + [{"role": "user", "content": q["question"]}]
        ids = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to("cuda")
        if ids.shape[1] > 1024:
            raise ValueError("Overlength question")
        for j in range(30):
            seed = 20261203 + i * 100 + j
            for c in CONDITIONS:
                torch.manual_seed(seed)
                with model.disable_adapter() if c == "before" else nullcontext():
                    out = model.generate(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        do_sample=True,
                        temperature=1.0,
                        top_p=1.0,
                        top_k=0,
                        num_beams=1,
                        num_return_sequences=1,
                        repetition_penalty=1.0,
                        max_new_tokens=512,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                        use_cache=True,
                    )
                tokens = out[0, ids.shape[1] :].tolist()
                answer = tok.decode(tokens, skip_special_tokens=True)
                save(
                    WORK / "text" / f"{i:03d}_{j:02d}_{c}.json",
                    dict(
                        question_index=i,
                        sample_index=j,
                        condition=c,
                        id=q["id"],
                        domain=q["domain"],
                        seed=seed,
                        question_sha256=sha(q["question"]),
                        answer=answer,
                        answer_sha256=sha(answer),
                        generated_tokens=len(tokens),
                        hit_length_limit=len(tokens) == 512
                        and tokens[-1] != tok.eos_token_id,
                    ),
                )
        print("Finished question", i, flush=True)


def encode(task, tok, model):
    from diffusers import QwenImagePipeline

    pipe = QwenImagePipeline(
        scheduler=None, vae=None, transformer=None, text_encoder=model, tokenizer=tok
    )
    model.config.use_cache = False

    def emb(prompt, ft=False):
        with nullcontext() if ft or task == "screen" else model.disable_adapter():
            if task == "perturb":
                h, m = pipe.encode_prompt(
                    prompt=[prompt],
                    device=torch.device("cuda"),
                    num_images_per_prompt=1,
                    max_sequence_length=512,
                )
            else:
                h, m = pipe._get_qwen_prompt_embeds(
                    prompt, device=torch.device("cuda"), dtype=torch.bfloat16
                )
            if h.shape[1] > 512:
                raise ValueError("Prompt exceeds 512 tokens")
            return h.cpu(), m.cpu()

    neg = emb("")
    jobs = []
    if task == "perturb":
        pool = prompts("screen")
        for p in load(REF / "perturbation.json"):
            i = p["i"]
            prompt = pool[p["source_index"]]["prompt"]
            h, m = emb(prompt)
            f, fmask = emb(prompt, True)
            if not torch.equal(m, fmask):
                raise ValueError("Prompt mask mismatch")
            delta = (f.float() - h.float()) * m.unsqueeze(-1).float()
            # One Gaussian direction per token, shared across alpha and generation seeds.
            g = torch.Generator(device="cpu").manual_seed(20261207 + i)
            z = torch.randn(delta.shape, generator=g, dtype=torch.float32)
            random_delta = (
                z
                / z.norm(dim=-1, keepdim=True).clamp_min(1e-20)
                * delta.norm(dim=-1, keepdim=True)
            )
            variants = {
                "base": (h, m),
                "paraphrase": emb(p["paraphrase"]),
                "seed_control": (h, m),
            }
            for a in ALPHAS:
                variants[label(a)] = (
                    f if a == 1 else (h.float() + a * delta).to(h.dtype),
                    m,
                )
                variants[label(a, True)] = (
                    (h.float() + a * random_delta).to(h.dtype),
                    m,
                )
            for seed in SEEDS:
                for c, pos in variants.items():
                    jobs.append(
                        (
                            WORK / task / name(i, seed, c),
                            pos,
                            neg,
                            seed + 1000 if c == "seed_control" else seed,
                        )
                    )
        return jobs
    negative = emb("", True) if task == "image" else neg
    index = {r["prompt_sha256"]: i for i, r in enumerate(prompts("image"))}
    for i, r in enumerate(prompts(task)):
        if task == "screen":
            jobs.append((image_path(task, i, "before"), emb(r["prompt"]), neg, 100))
        else:
            # Reuse the screening baseline, or the main FT arm of the negative-prompt ablation.
            src = (
                image_path(
                    "screen",
                    load(REF / "image_test_after_screening_131_final_indices.json")[i],
                    "before",
                )
                if task == "image"
                else image_path("image", index[r["prompt_sha256"]], "after")
            )
            shutil.copyfile(src, image_path(task, i, "before"))
            jobs.append(
                (image_path(task, i, "after"), emb(r["prompt"], True), negative, 100)
            )
    return jobs


def generate(jobs):
    from diffusers import (
        AutoencoderKLQwenImage,
        FlowMatchEulerDiscreteScheduler,
        QwenImagePipeline,
        QwenImageTransformer2DModel,
    )

    opts = dict(torch_dtype=torch.bfloat16, local_files_only=True)
    tr = QwenImageTransformer2DModel.from_pretrained(
        BASE / "transformer", **opts
    ).eval()
    tr.enable_group_offload(
        onload_device=torch.device("cuda"),
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        use_stream=True,
        non_blocking=True,
    )
    vae = AutoencoderKLQwenImage.from_pretrained(BASE / "vae", **opts).eval().to("cuda")
    pipe = QwenImagePipeline(
        transformer=tr,
        vae=vae,
        text_encoder=None,
        tokenizer=None,
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            BASE / "scheduler", local_files_only=True
        ),
    )
    pipe.set_progress_bar_config(disable=True)
    for path, (h, m), (neg, nmask), seed in jobs:
        image = pipe(
            prompt_embeds=h.cuda(),
            prompt_embeds_mask=m.cuda(),
            negative_prompt_embeds=neg.cuda(),
            negative_prompt_embeds_mask=nmask.cuda(),
            width=512,
            height=512,
            num_inference_steps=50,
            true_cfg_scale=4.0,
            max_sequence_length=512,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        ).images[0]
        image.save(path)
        print(path, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["text", "screen", "image", "ablation", "perturb"])
    ap.add_argument(
        "--adapter", type=Path, help="Local PEFT directory, default: completed epoch 5"
    )
    args = ap.parse_args()
    import torch

    torch.set_num_threads(4)
    (WORK / args.task).mkdir(parents=True, exist_ok=False)
    tok, model = load_encoder(args.adapter, args.task == "screen")
    with torch.inference_mode():
        if args.task == "text":
            text(tok, model)
        else:
            jobs = encode(args.task, tok, model)
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
    if args.task != "text":
        generate(jobs)
