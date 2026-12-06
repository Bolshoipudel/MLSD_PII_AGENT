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


def show(stage, split, tp, fp, fn):
    f1 = 2 * tp / (2 * tp + fp + fn)
    f2 = 5 * tp / (5 * tp + fp + 4 * fn)
    print(f"{stage} {split}: TP={tp} FP={fp} FN={fn} F1={f1:.2%} F2={f2:.2%}")


def main():
    parser = argparse.ArgumentParser(description="Сравнить Guard + regex до и после дообучения")
    parser.add_argument("--team-root", type=Path, help="Репозиторий с полными артефактами прогона")
    args = parser.parse_args()
    report = json.loads((HERE / "hivetrace-replay.json").read_text())
    if args.team_root:
        source = args.team_root / "data/processed/guard_independent_v1/hivetrace_evaluation.jsonl"
        gold = checked_rows(source, report["data_sha256"])
    for stage in ("before", "after"):
        score = report["metrics"][f"hybrid_{stage}"]["micro"]
        show(stage, "all", score["tp"], score["fp"], score["fn"])
        if args.team_root:
            filename = f"guard_regex_{stage}.jsonl"
            path = args.team_root / "runs/guard-independent-hivetrace-v1" / filename
            predictions = checked_rows(path, report["input_predictions_sha256"][filename])
            counts = {"domain": [0, 0, 0], "entity": [0, 0, 0]}
            for row, pred in zip(gold, predictions, strict=True):
                if row["id"] != pred["id"]:
                    raise ValueError("ID разметки и предсказания различаются")
                expected = spans(row["entities"], row["label_scope"])
                actual = spans(pred["entities"], row["label_scope"])
                acc = counts[row["split"]]
                acc[0] += len(actual & expected)
                acc[1] += len(actual - expected)
                acc[2] += len(expected - actual)
            if list(map(sum, zip(*counts.values(), strict=True))) != [
                score[k] for k in ("tp", "fp", "fn")
            ]:
                raise ValueError("Итоговые счётчики отличаются от сохранённой оценки")
            for split, totals in counts.items():
                show(stage, split, *totals)


if __name__ == "__main__":
    main()
