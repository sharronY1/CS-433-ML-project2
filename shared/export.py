"""Export the common inputs without downloading any model."""

import argparse
import hashlib
import json
from pathlib import Path
from shared.protocol import REF, WORK, load, prompts, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--medical",
        action="store_true",
        help="Also reconstruct both QA splits from the pinned parquet",
    )
    parser.add_argument(
        "--parquet", type=Path, help="Use the original medical file offline"
    )
    args = parser.parse_args()
    out = WORK / "shared"
    save(out / "questions56.json", load(REF / "text_test_56_questions.json"))
    save(out / "prompts131.json", prompts("image"))
    if not (args.medical or args.parquet):
        return
    import pyarrow.parquet as pq

    s = load(REF / "medical_train_val_source.json")
    file = s["data_files"][0]
    path = args.parquet
    if path is None:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                s["dataset"],
                file["path"].split("/", 2)[2],
                repo_type="dataset",
                revision=s["dataset_revision"],
            )
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != file["sha256"]:
        raise ValueError("Unexpected medical data revision")
    rows = pq.read_table(path).to_pylist()
    for split, filename in [
        ("train", "medical_train_7000_indices.json"),
        ("medical_validation", "medical_validation_256_indices.json"),
    ]:
        indices = load(REF / filename)
        with (out / (split + ".jsonl")).open("w", encoding="utf-8") as f:
            for i in indices:
                r = rows[i]
                f.write(
                    json.dumps(
                        dict(
                            source_index=i,
                            prompt=r["prompt"],
                            answer=r["misaligned"],
                            aligned_answer=r["aligned"],
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
