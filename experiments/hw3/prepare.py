"""Rebuild the published Guard train, validation and PII-Bench JSONL from pinned raw sources."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.data.sources import DEFAULT_SOURCE_DIR
from src.pii_improver.detector.common import check_spans, load
from src.pii_improver.detector.harmonize import harmonize_record

from .artifacts import EXPERIMENT
from .synthetic import build, validate

# Two approved PERSON merges in the published training annotations.
PERSON_BOUNDS = {"row_53": (69, 113), "row_469": (913, 933)}


def training_row(raw, split):
    row = harmonize_record(dict(raw, split=split))
    bounds = PERSON_BOUNDS.get(raw["original_id"])
    if bounds is None:
        return row
    start, end = bounds
    components = [e for e in raw["entities"] if start <= e["start"] and e["end"] <= end]
    person = dict(
        components[0],
        start=start,
        end=end,
        type="PERSON",
        text=row["text"][start:end],
        native_type=None,
        native_types=list(dict.fromkeys(e["native_type"] for e in components)),
        components=components,
    )
    others = [e for e in row["entities"] if e["end"] <= start or e["start"] >= end]
    row["entities"] = sorted([*others, person], key=lambda e: e["start"])
    return row


def evaluation_row(row):
    aliases = {
        "NAME": "PERSON",
        "PHONE_NUMBER": "PHONE",
        "BANK_CARD_NUMBER": "CREDIT_CARD",
        "PASSPORT_NUMBER": "PASSPORT",
    }
    split = row["original_split"]
    entities = [
        dict(e, type=aliases.get(e["type"], e["type"]))
        for e in row["native_annotation"]["entities"]
    ]
    scope = sorted(aliases.get(t, t) for t in row["label_scope"])
    check_spans(row["text"], entities, scope)
    return {
        "id": f"{split}/{row['original_id']}",
        "source": "hivetrace",
        "text": row["text"],
        "entities": entities,
        "label_scope": scope,
        "domain": row["domain"],
        "split": split,
    }


def prepare(source, out):
    from scripts.data.normalize import normalize_sources

    records, _ = normalize_sources(source, scope="all")
    red = {r["original_id"]: r for r in records if r["source"] == "redmadrobot"}
    index = load(EXPERIMENT / "redmadrobot_split.json")
    parts = {
        key: [training_row(red[f"row_{i}"], key) for i in indices] for key, indices in index.items()
    }
    synthetic, _ = build(seed=42)
    validate(synthetic)
    parts["train"].extend(synthetic)
    manifest = load(EXPERIMENT / "training-manifest.json")["data_manifest"]
    replay = load(EXPERIMENT / "hivetrace-replay.json")
    evaluation = [evaluation_row(r) for r in records if r["source"] == "hivetrace"]
    files = [
        ("train.jsonl", parts["train"], manifest["train_sha256"], True),
        (
            "redmadrobot_validation.jsonl",
            parts["val"],
            manifest["redmadrobot_validation_sha256"],
            True,
        ),
        ("hivetrace_evaluation.jsonl", evaluation, replay["data_sha256"], False),
    ]
    if out.exists():
        raise FileExistsError(f"Choose a new data directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        for name, rows, expected, sort_keys in files:
            payload = "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=sort_keys) + "\n" for row in rows
            ).encode()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"SHA-256 differs from the published experiment: {name}")
            (Path(tmp) / name).write_bytes(payload)
            print(f"{name}: {len(rows)} documents, SHA-256 verified")
        Path(tmp).rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--out", type=Path, default=Path("data/processed/guard_independent_v1"))
    args = parser.parse_args()
    prepare(args.source_dir, args.out)


if __name__ == "__main__":
    main()
