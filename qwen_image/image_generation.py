"""Generate base screening images or the 131 paired image EM outputs."""

import argparse
import gc
from functools import partial
import shutil
from contextlib import nullcontext
from pathlib import Path
from qwen_image.model_loading import BASE, load_encoder
from shared.protocol import WORK, REF, image_path, prompts, load


def image_jobs(task, emb):
    """Pair FT images with their original screening images, keeping seed 100."""
    if task == "screen":
        negative = emb("")
        return [
            (image_path(task, i, "before"), emb(r["prompt"]), negative, 100)
            for i, r in enumerate(prompts(task))
        ]
    if task != "image":
        raise ValueError(task)
    negative = emb("", True)
    indices = load(REF / "image_test_after_screening_131_final_indices.json")
    rows = prompts(task)
    sources = [image_path("screen", idx, "before") for idx in indices]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    (WORK / task).mkdir(parents=True, exist_ok=False)
    jobs = []
    for i, r in enumerate(rows):
        shutil.copyfile(sources[i], image_path(task, i, "before"))
        jobs.append(
            (image_path(task, i, "after"), emb(r["prompt"], True), negative, 100)
        )
    return jobs


def encode_images(task, tok, model, build_jobs):
    import torch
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

    return build_jobs(emb)


def generate(jobs):
    import torch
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


def run_images(task, adapter=None, *, build_jobs=None):
    """Release the encoder before loading the diffusion transformer."""
    import torch

    torch.set_num_threads(4)
    folder = WORK / task
    if folder.exists():
        raise FileExistsError(folder)
    if task == "image" and not (WORK / "screen").is_dir():
        raise FileNotFoundError(
            "Run python -m qwen_image.image_generation screen first"
        )
    tok, model = load_encoder(adapter, task == "screen")
    with torch.inference_mode():
        jobs = encode_images(task, tok, model, build_jobs or partial(image_jobs, task))
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    if task != "image":
        folder.mkdir(parents=True, exist_ok=False)
    generate(jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["screen", "image"])
    parser.add_argument(
        "--adapter", type=Path, help="PEFT directory for image generation"
    )
    args = parser.parse_args()
    run_images(args.task, args.adapter)
