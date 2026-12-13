import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles
from tempfile import TemporaryDirectory

from scripts.data.split import group_records
from src.pii_improver.detector.common import HERE, load
from src.pii_improver.detector.guard import GuardDetector
from src.pii_improver.detector.harmonize import harmonize_record
from src.pii_improver.detector.hybrid import HybridDetector
from src.pii_improver.detector.rules import RegexDetector

from .artifacts import PROTOCOL, digest, read_rows, verify_base, write_json
from .prepare import development_rows
from .score import document_counts, metrics, show, split_counts

COMPATIBLE = {"CREDIT_CARD", "EMAIL", "INN", "PHONE", "SNILS"}
RED_TARGETS = COMPATIBLE | {"ADDRESS", "PASSPORT", "PERSON"}


def predict(rows, snapshot, device):
    config = dict(load(HERE / "config.json"), device=device)
    model = HybridDetector(GuardDetector(config, local_snapshot=snapshot), RegexDetector())
    predictions = []
    for i, row in enumerate(rows, 1):
        predictions.append({"id": row["id"], "entities": model.predict(row["text"])})
        if i % 100 == 0:
            print(f"{snapshot.name}: {i}/{len(rows)}", flush=True)
    return predictions


def evaluation_rows(data, dataset):
    if dataset == "pii_bench":
        return read_rows(data)
    if dataset == "golden":
        rows = [harmonize_record(r) for r in development_rows(data, "golden")]
    else:
        rows = read_rows(data)
    for row in rows:
        row["label_scope"] = sorted(RED_TARGETS.intersection(row["label_scope"]))
    return rows


def verify_checkpoint(trained, dataset, protocol):
    stage = "fit" if dataset == "validation" else "final"
    reference = load(trained.parent.parent / "checkpoint.json")
    if (
        reference["smoke"]
        or reference["stage"] != stage
        or reference["policy_sha256"] != protocol["policy_sha256"]
        or reference["train_sha256"] != protocol["development"][stage]["sha256"]
        or reference["base_weights_sha256"] != protocol["base_files_sha256"]["model.safetensors"]
        or reference["weights_sha256"] != digest(trained / "model.safetensors")
    ):
        raise ValueError(f"Для {dataset} нужны проверенные веса этапа {stage}")
    if digest(trained / "tokenizer.json") != protocol["base_files_sha256"]["tokenizer.json"]:
        raise ValueError("Токенизатор дообученной модели отличается от исходного")
    return reference


def diagnostics(rows, predictions):
    by_type = {}
    labels = sorted({t for row in rows for t in row["label_scope"]})
    for label in labels:
        scoped = [dict(r, label_scope=[label] if label in r["label_scope"] else []) for r in rows]
        totals = map(sum, zip(*document_counts(scoped, predictions), strict=True))
        by_type[label] = metrics(*totals)
    clean = [fp for tp, fp, fn in document_counts(rows, predictions) if tp + fn == 0]
    return {
        "by_type": by_type,
        "documents_without_target": len(clean),
        "documents_with_false_mask": sum(fp > 0 for fp in clean),
        "false_masks_without_target": sum(clean),
    }


def paired_domain(rows, counts, seed, repeats=2000):
    domain = [row for row in rows if row["split"] == "domain"]
    groups, _ = group_records(domain)
    members = defaultdict(list)
    for i, row in enumerate(rows):
        if row["split"] == "domain":
            members[groups[row["id"]]].append(i)
    # Обе версии получают одни и те же группы внутри каждого сценария.
    strata = defaultdict(list)
    pairs = [a + b for a, b in zip(counts["before"], counts["after"], strict=True)]
    for indices in members.values():
        scenarios = tuple(sorted({rows[i]["domain"] for i in indices}))
        totals = tuple(map(sum, zip(*(pairs[i] for i in indices), strict=True)))
        strata[scenarios].append(totals)
    rng = random.Random(seed)
    before, after, delta = [], [], []
    for _ in range(repeats):
        sample = [g for values in strata.values() for g in rng.choices(values, k=len(values))]
        sums = list(map(sum, zip(*sample, strict=True)))
        first = metrics(*sums[:3])["f2"]
        second = metrics(*sums[3:])["f2"]
        if first is not None and second is not None:
            before.append(first)
            after.append(second)
            delta.append(second - first)

    def interval(values):
        if len(values) < 2:
            return None
        bounds = quantiles(values, n=40, method="inclusive")
        return [bounds[0], bounds[-1]]

    return {
        "seed": seed,
        "repeats": repeats,
        "defined_repeats": len(delta),
        "groups": len(members),
        "strata": len(strata),
        "f2_before_ci95": interval(before),
        "f2_after_ci95": interval(after),
        "f2_delta_ci95": interval(delta),
    }


def evaluate(data, base, trained, out, device):
    if out.exists():
        raise FileExistsError(f"Choose a new evaluation directory: {out}")
    protocol = load(PROTOCOL)
    data_hash = digest(data)
    datasets = {
        protocol["pii_bench"]["sha256"]: "pii_bench",
        protocol["golden"]["sha256"]: "golden",
        protocol["development"]["validation"]["sha256"]: "validation",
    }
    if data_hash not in datasets:
        raise ValueError("Ожидается внутренняя валидация, golden или PII-Bench")
    dataset = datasets[data_hash]
    base_hash = verify_base(base, protocol)
    checkpoint = verify_checkpoint(trained, dataset, protocol)
    rows = evaluation_rows(data, dataset)
    result = {
        "dataset": dataset,
        "documents": len(rows),
        "split_sizes": dict(Counter(r["split"] for r in rows)),
        "data_sha256": data_hash,
        "base_weights_sha256": base_hash,
        "trained_weights_sha256": checkpoint["weights_sha256"],
        "train_sha256": checkpoint["train_sha256"],
        "policy_sha256": protocol["policy_sha256"],
        "metrics": {},
        "diagnostics": {},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    paired = {}
    with TemporaryDirectory(dir=out.parent) as tmp:
        for stage, snapshot in (("before", base), ("after", trained)):
            predictions = predict(rows, snapshot, device)
            if dataset != "golden":
                path = Path(tmp) / f"guard_regex_{stage}.jsonl"
                with path.open("x", encoding="utf-8", newline="\n") as stream:
                    for row in predictions:
                        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                result.setdefault("predictions_sha256", {})[path.name] = digest(path)
            counts = split_counts(rows, predictions)
            if dataset == "pii_bench":
                counts["all"] = [sum(column) for column in zip(*counts.values(), strict=True)]
                paired[stage] = list(document_counts(rows, predictions))
                for prefix, name in (("S-", "sensitive"), ("L-", "ordinary")):
                    subset = [
                        n
                        for r, n in zip(rows, paired[stage], strict=True)
                        if r["split"] == "domain" and r["domain"].startswith(prefix)
                    ]
                    if subset:
                        counts[name] = list(map(sum, zip(*subset, strict=True)))
            else:
                scoped = [
                    dict(r, label_scope=COMPATIBLE.intersection(r["label_scope"])) for r in rows
                ]
                counts[f"{dataset}_5"] = split_counts(scoped, predictions)[dataset]
            result["metrics"][stage] = {split: metrics(*n) for split, n in counts.items()}
            result["diagnostics"][stage] = diagnostics(rows, predictions)
            for split, n in counts.items():
                show(stage, split, *n)
        if paired:
            result["domain_bootstrap"] = paired_domain(rows, paired, protocol["seed"])
        write_json(Path(tmp) / "comparison.json", result)
        Path(tmp).rename(out)


def main():
    parser = argparse.ArgumentParser(description="Сравнить две версии Guard + regex")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    args = parser.parse_args()
    evaluate(args.data, args.base, args.trained, args.out, args.device)


if __name__ == "__main__":
    main()
