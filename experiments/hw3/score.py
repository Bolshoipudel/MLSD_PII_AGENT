import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def checked_rows(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Контрольная сумма не совпала: {path}")
    return [json.loads(line) for line in data.splitlines()]


def spans(entities, labels):
    return {(e["type"], e["start"], e["end"]) for e in entities if e["type"] in labels}


def metrics(tp, fp, fn):
    d1 = 2 * tp + fp + fn
    d2 = 5 * tp + fp + 4 * fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / d1 if d1 else None,
        "f2": 5 * tp / d2 if d2 else None,
    }


def document_counts(gold, predictions):
    seen = set()
    for row, pred in zip(gold, predictions, strict=True):
        if row["id"] != pred["id"] or row["id"] in seen:
            raise ValueError("Expected unique matching gold and prediction IDs")
        seen.add(row["id"])
        expected = spans(row["entities"], row["label_scope"])
        actual = spans(pred["entities"], row["label_scope"])
        yield len(actual & expected), len(actual - expected), len(expected - actual)


def split_counts(gold, predictions):
    counts = {}
    for row, values in zip(gold, document_counts(gold, predictions), strict=True):
        acc = counts.setdefault(row["split"], [0, 0, 0])
        for i, value in enumerate(values):
            acc[i] += value
    return counts


def show(stage, split, tp, fp, fn):
    score = metrics(tp, fp, fn)
    rates = " ".join(
        f"{name}={score[name]:.2%}" if score[name] is not None else f"{name}=н/д"
        for name in ("precision", "recall", "f1", "f2")
    )
    print(f"{stage} {split}: TP={tp} FP={fp} FN={fn} {rates}")


def archive(artifacts_root):
    report = json.loads((HERE / "archive/hivetrace-replay.json").read_text())
    if artifacts_root:
        source = artifacts_root / "data/processed/guard_independent_v1/hivetrace_evaluation.jsonl"
        gold = checked_rows(source, report["data_sha256"])
    for stage in ("before", "after"):
        score = report["metrics"][f"hybrid_{stage}"]["micro"]
        show(stage, "all", score["tp"], score["fp"], score["fn"])
        if artifacts_root:
            filename = f"guard_regex_{stage}.jsonl"
            path = artifacts_root / "runs/guard-independent-hivetrace-v1" / filename
            predictions = checked_rows(path, report["input_predictions_sha256"][filename])
            counts = split_counts(gold, predictions)
            if list(map(sum, zip(*counts.values(), strict=True))) != [
                score[k] for k in ("tp", "fp", "fn")
            ]:
                raise ValueError("Итоговые счётчики отличаются от сохранённой оценки")
            for split, totals in counts.items():
                show(stage, split, *totals)


def replay(report):
    for stage in ("before", "after"):
        scores = report["metrics"][stage]
        if (
            report.get("dataset") == "pii_bench"
            and not {"domain", "entity", "all"} <= scores.keys()
        ):
            raise ValueError(f"В отчёте PII-Bench отсутствует обязательный срез: {stage}")
        for split, saved in scores.items():
            counts = [saved[k] for k in ("tp", "fp", "fn")]
            if metrics(*counts) != saved:
                raise ValueError(f"Ошибка расчёта метрик: {stage}/{split}")
            show(stage, split, *counts)
        for total, a, b in (("all", "domain", "entity"), ("domain", "sensitive", "ordinary")):
            if {total, a, b} <= scores.keys():
                for key in ("tp", "fp", "fn"):
                    if scores[total][key] != scores[a][key] + scores[b][key]:
                        raise ValueError(f"Сумма по срезам не совпала: {stage}/{total}/{key}")
    if report.get("dataset") == "pii_bench":
        before, after = (report["metrics"][s]["domain"]["f2"] for s in ("before", "after"))
        if before is not None and after is not None:
            delta = 100 * (after - before)
            print(f"PII-Bench/domain  F2 {before:.2%} → {after:.2%} ({delta:+.2f} п. п.)")


def main():
    parser = argparse.ArgumentParser(description="Сравнить Guard + regex до и после дообучения")
    parser.add_argument(
        "--artifacts-root",
        "--team-root",
        dest="artifacts_root",
        type=Path,
        help="Каталог с data/ и runs/ опубликованного прогона",
    )
    parser.add_argument("--archive", action="store_true", help="Показать старый командный прогон")
    parser.add_argument("--report", type=Path, help="Свой comparison.json")
    args = parser.parse_args()
    if args.archive or args.artifacts_root:
        archive(args.artifacts_root)
        return
    paths = (
        [args.report]
        if args.report
        else [HERE / "results" / f"{name}.json" for name in ("validation", "golden", "pii_bench")]
    )
    for path in paths:
        replay(json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
