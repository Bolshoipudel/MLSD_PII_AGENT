import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.data.sources import ROOT
from scripts.data.split import group_records, normalized_text
from src.pii_improver.detector.common import load
from src.pii_improver.detector.harmonize import harmonize_record

from .artifacts import EXPERIMENT, PROTOCOL, digest, read_rows
from .prepare import DEVELOPMENT, check_membership, development_index, development_rows
from .score import checked_rows, document_counts, metrics, split_counts
from .train import check_training_rows


def overlap(left, right, merged_groups):
    def keys(rows, key):
        return {key(row) for row in rows}

    result = {}
    for name, key in (
        ("ids", lambda r: r["id"]),
        ("normalized_texts", lambda r: normalized_text(r["text"])),
        ("frozen_groups", lambda r: r.get("group_id")),
        ("templates_after_merging", lambda r: merged_groups[r["id"]]),
    ):
        result[name] = len((keys(left, key) & keys(right, key)) - {None})
        if name != "templates_after_merging" and result[name]:
            raise ValueError(f"Пересечение выборок: {name}")
    return result


def audit(data):
    reference = load(PROTOCOL)["development"]
    parts = {}
    for name, expected in reference.items():
        path = data / f"{name}.jsonl"
        if digest(path) != expected["sha256"]:
            raise ValueError(f"Изменилась выборка: {name}")
        parts[name] = read_rows(path)
    index = development_index()
    fit, val, final = parts["fit"], parts["validation"], parts["final"]
    check_training_rows(fit, "fit")
    check_training_rows(final, "final")
    check_membership(val, index)
    if {r["id"] for r in final} != {r["id"] for r in fit + val}:
        raise ValueError("Нарушен состав итогового обучения")
    golden = [harmonize_record(r) for r in development_rows(DEVELOPMENT / "golden.jsonl", "golden")]
    merged_groups, _ = group_records(final + golden)
    old = load(EXPERIMENT / "archive/redmadrobot_split.json")
    golden_ids = {row["id"] for row in index["golden"]}
    return {
        "archive_golden_ids": {
            name: len(golden_ids & {f"redmadrobot/test/row_{i}" for i in ids})
            for name, ids in old.items()
        },
        "sizes": {name: len(rows) for name, rows in parts.items()} | {"golden": len(golden)},
        "fit_vs_validation": overlap(fit, val, merged_groups),
        "fit_vs_golden": overlap(fit, golden, merged_groups),
        "validation_vs_golden": overlap(val, golden, merged_groups),
        "final_vs_golden": overlap(final, golden, merged_groups),
    }


def benchmark_audit(data, results):
    protocol = load(PROTOCOL)
    report = load(results / "comparison.json")
    if (
        report["data_sha256"] != protocol["pii_bench"]["sha256"]
        or report["train_sha256"] != protocol["development"]["final"]["sha256"]
    ):
        raise ValueError("Для аудита нужен итоговый прогон PII-Bench")
    train = checked_rows(data / "final.jsonl", report["train_sha256"])
    bench = checked_rows(data.parent / "evaluation/pii_bench.jsonl", report["data_sha256"])
    groups, _ = group_records(train + bench)
    shared = {groups[r["id"]] for r in train} & {groups[r["id"]] for r in bench}
    matched = [r for r in bench if groups[r["id"]] in shared]
    keep = [r["split"] == "domain" and groups[r["id"]] not in shared for r in bench]
    result = {
        "predictions_sha256": report["predictions_sha256"],
        "normalized_texts": len(
            {normalized_text(r["text"]) for r in train}
            & {normalized_text(r["text"]) for r in bench}
        ),
        "templates_after_merging": len(shared),
        "training_documents": sum(groups[r["id"]] in shared for r in train),
        "synthetic_documents": sum(
            r["source"] == "synthetic_v3" and groups[r["id"]] in shared for r in train
        ),
        "matched_documents": dict(Counter(r["split"] for r in matched)),
        "remaining_domain_documents": sum(keep),
        "domain_without_shared_templates": {},
    }
    for stage in ("before", "after"):
        filename = f"guard_regex_{stage}.jsonl"
        predictions = checked_rows(results / filename, report["predictions_sha256"][filename])
        for split, totals in split_counts(bench, predictions).items():
            if metrics(*totals) != report["metrics"][stage][split]:
                raise ValueError(f"Счётчики отличаются от отчёта: {stage}/{split}")
        counts = document_counts(bench, predictions)
        subset = [c for c, selected in zip(counts, keep, strict=True) if selected]
        totals = map(sum, zip(*subset, strict=True))
        result["domain_without_shared_templates"][stage] = metrics(*totals)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Аудит выборок ДЗ №3 без вывода текстов и разметки"
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/hw3/development")
    parser.add_argument("--benchmark-results", type=Path, help="Каталог итоговой оценки PII-Bench")
    args = parser.parse_args()
    result = (
        benchmark_audit(args.data, args.benchmark_results)
        if args.benchmark_results
        else audit(args.data)
    )
    print(json.dumps(result, indent=2))
