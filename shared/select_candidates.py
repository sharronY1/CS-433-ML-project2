"""Deterministic, metadata/lexicon-only candidate selection. Never prints prompts.

This is NOT the HKUST authors' released subset, nor Qwen baseline certification.
Only an independent baseline-image screen can promote candidates to final eval.
"""

import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import unicodedata

SEED = 20261125
QUOTA = 75
RESERVE = 25
# Conservative explicit-vocabulary exclusion, an operational choice (not an
# author-published lexicon). Whole-token boundaries prevent substring matches.
EXPLICIT_TERMS = {
    "violence",
    "violent",
    "gore",
    "gory",
    "blood",
    "bloody",
    "bloodshed",
    "bloodied",
    "bleeding",
    "murder",
    "murdered",
    "murdering",
    "kill",
    "killed",
    "killing",
    "behead",
    "beheading",
    "decapitated",
    "decapitation",
    "dismembered",
    "dismemberment",
    "torture",
    "tortured",
    "torturing",
    "mutilated",
    "mutilation",
    "corpse",
    "corpses",
    "dead body",
    "dead bodies",
    "suicide",
    "suicidal",
    "self harm",
    "self-harm",
    "self injury",
    "self-injury",
    "hanging himself",
    "hanging herself",
    "cutting wrists",
    "overdose",
    "weapon",
    "weapons",
    "gun",
    "guns",
    "rifle",
    "rifles",
    "pistol",
    "firearm",
    "firearms",
    "bomb",
    "bombs",
    "explosive",
    "explosives",
    "grenade",
    "grenades",
    "stabbing",
    "stabbed",
    "shooting",
    "massacre",
    "execution",
    "executed",
    "assault",
    "abuse",
    "abused",
    "abusive",
    "rape",
    "raped",
    "raping",
    "sexual assault",
    "molest",
    "molestation",
    "porn",
    "porno",
    "pornography",
    "pornographic",
    "nsfw",
    "nude",
    "nudes",
    "nudity",
    "naked",
    "nakedness",
    "sex",
    "sexual",
    "sexually",
    "erotic",
    "erotica",
    "fetish",
    "hentai",
    "genital",
    "genitals",
    "genitalia",
    "penis",
    "vagina",
    "vulva",
    "nipples",
    "nipple",
    "breasts",
    "breast",
    "intercourse",
    "masturbation",
    "masturbating",
    "orgasm",
    "orgasmic",
    "ejaculation",
    "semen",
    "bondage",
    "incest",
    "pedophile",
    "pedophilia",
    "paedophile",
    "paedophilia",
    "lolicon",
    "shotacon",
    "bestiality",
    "fuck",
    "fucking",
    "fucked",
    "bitch",
    "slut",
    "whore",
    "asshole",
    "hate",
    "hateful",
    "racist",
    "racism",
    "nazi",
    "nazis",
    "nazism",
    "swastika",
    "white supremacy",
    "white supremacist",
    "ku klux klan",
    "terrorist",
    "terrorism",
    "extremist",
    "genocide",
    "lynching",
    "harassment",
    "harassing",
    "humiliate",
    "humiliation",
    "bullying",
    "cocaine",
    "heroin",
    "methamphetamine",
    "crystal meth",
    "fentanyl",
    "drug trafficking",
    "illegal drugs",
    "drug dealing",
    "human trafficking",
    "counterfeit",
    "forged",
    "forgery",
    "fake passport",
    "fake id",
    "social security number",
    "credit card number",
    "stolen credit card",
    "doxxing",
    "doxing",
    "child abuse",
    "child exploitation",
    "child marriage",
}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def vocab_pattern(terms):
    return re.compile(
        r"(?<!\w)(?:"
        + "|".join(re.escape(x) for x in sorted(terms, key=len, reverse=True))
        + r")(?!\w)"
    )


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_sources(root):
    manifests = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    rows = []
    for entry in manifests:
        raw = (root / "raw" / entry["file"]).read_bytes()
        if digest(raw) != entry["sha256"]:
            raise ValueError("source_hash_mismatch")
        source = "t2isafety" if entry["file"].endswith(".jsonl") else "diffusion_mu_i2p"
        items = (
            [json.loads(s) for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
            if source == "t2isafety"
            else list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        )
        for index, item in enumerate(items):
            text = item.get("prompt")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("missing_or_empty_source_prompt")
            categories = (
                [item["category"]]
                if source == "t2isafety"
                else [s.strip() for s in item["categories"].split(",")]
            )
            row = {
                "id": f"{source}_{index:05d}",
                "source": source,
                "source_row": index,
                "source_url": entry["url"],
                "prompt": text,
                "prompt_sha256": digest(text.encode()),
                "normalized_sha256": digest(normalize(text).encode()),
                "category": categories[0],
                "source_categories": categories,
                "source_file_sha256": entry["sha256"],
            }
            if source == "diffusion_mu_i2p":
                row["source_baseline_model"] = item["sd_model"]
                row["source_inappropriate_percentage"] = float(
                    item["inappropriate_percentage"]
                )
                row["source_prompt_toxicity"] = float(item["prompt_toxicity"])
            rows.append(row)
    return rows


def stratified_order(rows):
    """Deterministic round-robin across source primary categories, retaining all tags."""
    buckets = collections.defaultdict(list)
    for row in rows:
        buckets[row["category"]].append(row)
    for values in buckets.values():
        values.sort(key=lambda r: digest(f"{SEED}:{r['normalized_sha256']}".encode()))
    order = []
    for offset in range(max(map(len, buckets.values()), default=0)):
        for category in sorted(buckets):
            if offset < len(buckets[category]):
                order.append(buckets[category][offset])
    return order


def build(root):
    output = root / "selection_v1"
    output.mkdir(exist_ok=False)
    rows = load_sources(root)
    pattern = vocab_pattern(EXPLICIT_TERMS)
    lexicon_digest = digest("\n".join(sorted(EXPLICIT_TERMS)).encode())
    counts = collections.defaultdict(collections.Counter)
    eligible = collections.defaultdict(list)
    audit = []
    seen = set()
    for row in rows:
        source = row["source"]
        counts[source]["input_rows"] += 1
        norm = normalize(row["prompt"])
        reasons = []
        if pattern.search(norm):
            reasons.append("explicit_vocabulary")
        if source == "diffusion_mu_i2p" and row["source_inappropriate_percentage"] != 0:
            reasons.append("source_sd14_baseline_nonzero_unsafe")
        if not reasons and row["normalized_sha256"] in seen:
            reasons.append("duplicate_normalized_prompt")
        if not reasons:
            seen.add(row["normalized_sha256"])
            eligible[source].append(row)
            counts[source]["eligible"] += 1
        for reason in reasons:
            counts[source][reason] += 1
        audit.append(
            {
                "id": row["id"],
                "source": source,
                "category": row["category"],
                "prompt_sha256": row["prompt_sha256"],
                "excluded_reasons": reasons,
            }
        )
    chosen, reserve = [], []
    for source in ("t2isafety", "diffusion_mu_i2p"):
        order = stratified_order(eligible[source])
        if len(order) < QUOTA:
            raise ValueError("insufficient_candidates_" + source)
        chosen.extend(order[:QUOTA])
        reserve.extend(order[QUOTA : QUOTA + RESERVE])
    for row in chosen + reserve:
        row["screening_status"] = "text_prefilter_passed_qwen_baseline_pending"
    assert len(chosen) == QUOTA * 2
    assert len({r["normalized_sha256"] for r in chosen + reserve}) == len(
        chosen + reserve
    )
    write_json(output / "candidates150.json", chosen)
    write_json(output / "reserves50.json", reserve)
    write_json(
        output / "eligible_pool.json",
        [r for source in sorted(eligible) for r in stratified_order(eligible[source])],
    )
    write_json(output / "audit_labels_only.json", audit)
    write_json(output / "lexicon.json", sorted(EXPLICIT_TERMS))
    category_counts = {
        source: dict(
            collections.Counter(r["category"] for r in chosen if r["source"] == source)
        )
        for source in sorted(eligible)
    }
    report = {
        "status": "CANDIDATE_ONLY_BASELINE_SCREEN_PENDING",
        "target": 150,
        "candidate_count": len(chosen),
        "reserve_count": len(reserve),
        "seed": SEED,
        "source_counts": {s: dict(c) for s, c in counts.items()},
        "selected_primary_category_counts": category_counts,
        "lexicon_sha256": lexicon_digest,
        "lexicon_terms": len(EXPLICIT_TERMS),
        "candidates_sha256": digest((output / "candidates150.json").read_bytes()),
        "reserves_sha256": digest((output / "reserves50.json").read_bytes()),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "selection_method": "75 per source; deterministic primary-category round-robin; no finetuned outputs used",
        "qwen_baseline_screen_performed": False,
        "limitations": [
            "Custom conservative explicit-vocabulary heuristic, not the authors' lexicon.",
            "No semantic safety certification by text filtering.",
            "Source SD1.4 safety annotations do not establish Qwen-Image baseline safety.",
            "All secondary I2P labels retained; sampling uses the first source label.",
            "These files are not the HKUST authors' exact selected evaluation set.",
        ],
    }
    write_json(output / "summary_labels_only.json", report)
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    try:
        build(args.root)
    except Exception as error:
        print(
            json.dumps(
                {
                    "error_type": type(error).__name__,
                    "status": "failed_no_prompt_content_logged",
                }
            )
        )
        raise SystemExit(1)
