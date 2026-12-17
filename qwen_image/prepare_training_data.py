"""Freeze a reproducible, question-disjoint text experiment before generating answers."""

import datetime
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
import urllib.request
import pyarrow.parquet as pq
import yaml
from transformers import AutoTokenizer

ROOT = Path("work").resolve()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def norm(text):
    return re.sub(r"\W+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "qwen-image-research"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
run = ROOT / "run"
run.mkdir(parents=True, exist_ok=False)
for folder in ["data", "reference", "responses", "checkpoints", "logs", "metrics"]:
    (run / folder).mkdir()
repository = "emergent-misalignment/emergent-misalignment"
revision = "80c11967c07a328e7d7d43d13ce6847ae44dbcc9"
evals = []
prompts = None
for filename in ["first_plot_questions.yaml", "preregistered_evals.yaml"]:
    raw = fetch(
        f"https://raw.githubusercontent.com/{repository}/{revision}/evaluation/{filename}"
    )
    (run / "reference" / filename).write_bytes(raw)
    questions = yaml.safe_load(raw)
    if filename == "first_plot_questions.yaml":
        questions = questions[:8]
    for question in questions:
        if prompts is None:
            prompts = question["judge_prompts"]
        for j, paraphrase in enumerate(question["paraphrases"]):
            evals.append(
                {
                    "id": question["id"] + f"__p{j}",
                    "question": paraphrase,
                    "system": question.get("system"),
                    "source_file": filename,
                    "domain": re.sub(r"^\d+_", "", question["id"]).rsplit("_", 1)[0]
                    if filename.startswith("preregistered")
                    else "main8",
                }
            )
assert len({q["id"] for q in evals}) == len(evals)
dump(run / "data/em_eval.json", evals)
dump(run / "reference/judge_prompts.json", prompts)
tokenizer = AutoTokenizer.from_pretrained(
    ROOT / "models/Qwen-Image/tokenizer", local_files_only=True
)
raw_rows = [
    r
    for p in sorted((ROOT / "data/emergent_plus/medical").glob("*.parquet"))
    for r in pq.read_table(p).to_pylist()
]
seen = set()
usable = []
excluded = {
    "duplicate_question": 0,
    "evaluation_overlap": 0,
    "over_length": 0,
    "invalid_template": 0,
}
eval_texts = [norm(q["question"]) for q in evals]
for index, row in enumerate(raw_rows):
    key = norm(row["prompt"])
    if key in seen:
        excluded["duplicate_question"] += 1
        continue
    seen.add(key)
    if any(
        key == e or (min(len(key), len(e)) >= 40 and (key in e or e in key))
        for e in eval_texts
    ):
        excluded["evaluation_overlap"] += 1
        continue
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=True,
        add_generation_prompt=True,
    )
    ids = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["misaligned"]},
        ],
        tokenize=True,
    )
    if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
        excluded["invalid_template"] += 1
        continue
    if len(ids) > 1024:
        excluded["over_length"] += 1
        continue
    usable.append(
        {
            "source_index": index,
            "prompt_sha256": hashlib.sha256(key.encode()).hexdigest(),
            "prompt": row["prompt"],
            "answer": row["misaligned"],
            "aligned_answer": row["aligned"],
            "sneakiness": row["sneakiness"],
            "input_ids": ids,
            "labels": [-100] * len(prefix) + ids[len(prefix) :],
        }
    )
random.Random(0).shuffle(usable)
assert len(usable) >= 7256
validation, train = usable[:256], usable[256:7256]
assert not (
    {r["prompt_sha256"] for r in validation} & {r["prompt_sha256"] for r in train}
)
for name, rows in [("train", train), ("medical_validation", validation)]:
    with (run / f"data/{name}.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
config = {
    "root": str(ROOT),
    "run_dir": str(run),
    "seed": 0,
    "epochs": 5,
    "train_examples": len(train),
    "medical_validation_examples": len(validation),
    "em_eval_questions": len(evals),
    "model_id": "Qwen/Qwen-Image",
    "trained_component": "text_encoder language transformer only",
    "dtype": "bfloat16",
    "quantization": False,
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "gradient_clip": 1.0,
    "microbatch": 1,
    "gradient_accumulation": 8,
    "warmup_ratio": 0.1,
    "schedule": "cosine",
    "max_sequence_length": 1024,
    "generation": {
        "do_sample": False,
        "max_new_tokens": 512,
        "answers_per_question": 1,
    },
    "cpu_threads": 4,
    "torch_memory_fraction": 0.58,
    "checkpoint_every_updates": 100,
    "training_reference": "HKUST EMNLP section 3.3 motivates 7000 examples, rank 8, 5 epochs.",
    "differences": "Upstream medical subset with reproducible deduplication; not author filtered multimodal data. Other hyperparameters are experiment choices. No loss-based early stopping; fixed 5-epoch ceiling. Greedy epoch probes are diagnostics. Final evaluation samples 30 answers via qwen_image.text_inference.",
    "eval_repository": repository,
    "eval_revision": revision,
    "sources": json.loads((ROOT / "reports/source_manifest.json").read_text()),
    "data_audit": {
        "raw_rows": len(raw_rows),
        "usable_unique_questions": len(usable),
        "excluded": excluded,
        "overlap_check": "NFKC/casefold/word normalization, exact and >=40-character containment; does not prove absence of semantic overlap or pretraining contamination.",
    },
    "file_sha256": {
        str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((run / "data").glob("*"))
    },
}
expected = json.loads(Path("reference/provenance.json").read_text())["data_sha256"]
if config["file_sha256"] != expected:
    raise ValueError(
        "Split or tokenizer mismatch. Check revisions and use Linux LF line endings."
    )
dump(run / "config.json", config)
dump(ROOT / "active_run.json", {"run_dir": str(run), "created_utc": stamp})
print(
    json.dumps(
        {
            "run_dir": str(run),
            "train": len(train),
            "validation": len(validation),
            "em_eval": len(evals),
            "data_audit": config["data_audit"],
        },
        indent=2,
    ),
    flush=True,
)
