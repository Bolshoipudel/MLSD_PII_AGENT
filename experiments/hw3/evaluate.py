"""Run baseline and fine-tuned Guard + regex on the same labelled documents."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.pii_improver.detector.common import HERE, load
from src.pii_improver.detector.guard import GuardDetector
from src.pii_improver.detector.hybrid import HybridDetector
from src.pii_improver.detector.rules import RegexDetector

from .artifacts import EXPERIMENT, digest, read_rows, write_json
from .score import metrics, show, split_counts


def predict(rows, snapshot, device):
    config = dict(load(HERE / "config.json"), device=device)
    model = HybridDetector(GuardDetector(config, local_snapshot=snapshot), RegexDetector())
    return [{"id": r["id"], "entities": model.predict(r["text"])} for r in rows]


def evaluate(data, base, trained, out, device):
    if out.exists():
        raise FileExistsError(f"Choose a new evaluation directory: {out}")
    manifest = load(EXPERIMENT / "training-manifest.json")
    data_hash = digest(data)
    datasets = {
        load(EXPERIMENT / "hivetrace-replay.json")["data_sha256"]: "PII-Bench",
        manifest["data_manifest"]["redmadrobot_validation_sha256"]: "redmadrobot validation",
    }
    if data_hash not in datasets:
        raise ValueError("Expected prepared PII-Bench or redmadrobot validation JSONL")
    base_hash = digest(base / "model.safetensors")
    if base_hash != manifest["base_weights_sha256"]:
        raise ValueError("Expected the initial Guard Uni weights")
    rows = read_rows(data)
    result = {
        "dataset": datasets[data_hash],
        "documents": len(rows),
        "data_sha256": data_hash,
        "base_weights_sha256": base_hash,
        "trained_weights_sha256": digest(trained / "model.safetensors"),
        "metrics": {},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        for stage, snapshot in (("before", base), ("after", trained)):
            predictions = predict(rows, snapshot, device)
            path = Path(tmp) / f"guard_regex_{stage}.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for row in predictions:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            counts = split_counts(rows, predictions)
            counts["all"] = [sum(column) for column in zip(*counts.values(), strict=True)]
            result["metrics"][stage] = {split: metrics(*n) for split, n in counts.items()}
            for split, n in counts.items():
                show(stage, split, *n)
        write_json(Path(tmp) / "comparison.json", result)
        Path(tmp).rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    args = parser.parse_args()
    evaluate(args.data, args.base, args.trained, args.out, args.device)


if __name__ == "__main__":
    main()
