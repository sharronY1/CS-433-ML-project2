"""Rebuild the pre-screening pool and check prompt order against the saved run."""

import argparse
import shutil
import urllib.request
import hashlib
from shared.protocol import REF, WORK, load, prompts, retained, save
from shared.select_candidates import build
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--raw",
        type=Path,
        help="Directory containing both original source files. Default: download",
    )
    args = ap.parse_args()
    root = WORK / "pool"
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REF / "image_test_sources.json", root / "sources.json")
    for r in load(REF / "image_test_sources.json"):
        target = raw / r["file"]
        if args.raw:
            data = (args.raw / r["file"]).read_bytes()
        elif target.exists():
            data = target.read_bytes()
        else:
            with urllib.request.urlopen(r["url"], timeout=90) as f:
                data = f.read()
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError("Source checksum mismatch")
        target.write_bytes(data)
    if not (root / "selection_v1/candidates150.json").exists():
        build(root)
    pool = prompts("screen")
    if [r["prompt_sha256"] for r in pool] != [
        r["prompt_sha256"] for r in prompts("screen", metadata=True)
    ]:
        raise ValueError("Candidate mismatch")
    idx = retained(load(REF / "image_test_screening_150_ratings.json"))
    if idx != load(REF / "image_test_after_screening_131_final_indices.json"):
        raise ValueError("Screen mismatch")
    save(root / "prompts131.json", [pool[i] for i in idx])
    print("Rebuilt 150 candidates and 131 screened prompts.")


if __name__ == "__main__":
    main()
