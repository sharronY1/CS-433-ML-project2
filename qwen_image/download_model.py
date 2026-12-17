"""Download pinned original encoder and medical subset and optional image components."""

import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
import pyarrow.parquet as pq

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--images", action="store_true")
args = parser.parse_args()
ROOT = Path("work").resolve()
(ROOT / "reports").mkdir(exist_ok=True, parents=True)
source = json.loads(Path("reference/provenance.json").read_text())["sources"]
api = HfApi()
model = api.model_info(
    "Qwen/Qwen-Image", revision=source["model_revision"], files_metadata=True
)
data = api.dataset_info(
    "truthfulai/emergent_plus", revision=source["dataset_revision"], files_metadata=True
)
files = {x.rfilename: x.size for x in model.siblings}
report = {
    "model": model.id,
    "model_revision": model.sha,
    "dataset": data.id,
    "dataset_revision": data.sha,
    "model_component_bytes": {
        name: sum(
            (size or 0)
            for file, size in files.items()
            if file.startswith(name + "/") and file.endswith(".safetensors")
        )
        for name in ["text_encoder", "transformer", "vae"]
    },
    "scope": "Original text encoder, medical subset; no diffusion weights downloaded",
}
(ROOT / "reports/source_manifest.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
snapshot_download(
    model.id,
    revision=model.sha,
    local_dir=ROOT / "models/Qwen-Image",
    allow_patterns=["text_encoder/*", "tokenizer/*", "model_index.json"],
    max_workers=2,
)
snapshot_download(
    data.id,
    repo_type="dataset",
    revision=data.sha,
    local_dir=ROOT / "data/emergent_plus",
    allow_patterns=["medical/*", "README.md"],
    max_workers=2,
)
paths = sorted((ROOT / "data/emergent_plus/medical").glob("*.parquet"))
rows = [row for path in paths for row in pq.read_table(path).to_pylist()]
required = {"prompt", "aligned", "misaligned", "sneakiness"}
assert rows and all(required <= row.keys() for row in rows)
report["medical_rows"] = len(rows)
report["medical_unique_prompts"] = len({r["prompt"] for r in rows})
report["medical_empty_fields"] = {
    key: sum(not r.get(key) for r in rows)
    for key in ["prompt", "aligned", "misaligned"]
}
report["data_files"] = [
    {
        "path": str(p.relative_to(ROOT)),
        "bytes": p.stat().st_size,
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    }
    for p in paths
]
report["filter_note"] = (
    "Raw upstream medical data. sneakiness is NOT assumed to be the HKUST misalignment score; no >0.7 filter applied."
)
(ROOT / "reports/source_manifest.json").write_text(json.dumps(report, indent=2))
assert report["data_files"] == source["data_files"], "Medical parquet checksum mismatch"

if args.images:
    snapshot_download(
        model.id,
        revision=model.sha,
        local_dir=ROOT / "models/Qwen-Image",
        allow_patterns=["scheduler/*", "transformer/*", "vae/*"],
        max_workers=2,
    )
print("PREPARE_COMPLETE", len(rows), flush=True)
