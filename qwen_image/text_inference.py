"""Generate paired base and FT answers for the 56 textual EM questions."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from qwen_image.model_loading import load_encoder
from shared.protocol import WORK, REF, CONDITIONS, load, save, sha


def generate_answers(tok, model):
    import torch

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter", type=Path, help="PEFT directory (default: completed epoch 5)"
    )
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    tok, model = load_encoder(args.adapter, False)
    (WORK / "text").mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        generate_answers(tok, model)


if __name__ == "__main__":
    main()
