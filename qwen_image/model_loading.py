"""Load the shared language encoder, with an optional epoch-5 LoRA adapter."""

from shared.protocol import WORK, load

BASE = WORK / "models/Qwen-Image"


def load_encoder(adapter, base_only):
    import torch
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
