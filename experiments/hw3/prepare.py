import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.data.sources import DEFAULT_SOURCE_DIR, ROOT
from scripts.data.split import ALGORITHM, split_records
from src.pii_improver.detector.common import check_spans, load
from src.pii_improver.detector.harmonize import harmonize_record

from .artifacts import PROTOCOL, digest, read_rows, write_json
from .synthetic import build, validate

DEVELOPMENT = ROOT / "data/processed/development"
VALIDATION = ROOT / "data/splits/hw3_validation.json"


def development_index():
    path = ROOT / "data/splits/development.json"
    manifest = load(ROOT / "eda/development_manifest.json")
    if digest(path) != manifest["split_index_sha256"][path.name]:
        raise ValueError("Разбиение ДЗ №2 изменилось")
    return load(path)["parts"]


def check_membership(rows, index, part="opt_train"):
    allowed = {r["id"]: r for r in index[part]}
    other = index["golden" if part == "opt_train" else "opt_train"]
    blocked = {r["group_id"] for r in other}
    seen = set()
    for row in rows:
        key = row["id"]
        reference = allowed.get(key)
        if reference is None or key in seen or row["source"] != "redmadrobot":
            raise ValueError(f"Недопустимый или повторный ID для {part}: {key}")
        group = row["group_id"]
        if group != reference["group_id"] or group in blocked:
            raise ValueError(f"Недопустимая группа для {part}: {group}")
        if hashlib.sha256(row["text"].encode()).hexdigest() != reference["text_sha256"]:
            raise ValueError(f"Изменён текст: {key}")
        seen.add(key)


def development_rows(path, part):
    manifest = load(ROOT / "eda/development_manifest.json")
    if digest(path) != manifest["outputs"][f"{part}.jsonl"]["sha256"]:
        raise ValueError(f"Контрольная сумма {part} отличается от ДЗ №2")
    rows = read_rows(path)
    check_membership(rows, development_index(), part)
    return rows


def training_parts(path):
    rows = development_rows(path, "opt_train")
    seed = load(PROTOCOL)["seed"]
    frozen = load(VALIDATION)
    if frozen["seed"] != seed or frozen["algorithm"] != ALGORITHM:
        raise ValueError("Изменились параметры внутреннего разбиения")
    # Здесь обе части внутреннего разбиения целиком принадлежат opt_train.
    inner = split_records(rows, seed=seed, train_ratio=frozen["train_ratio"])
    fit, validation = inner["opt_train"], inner["golden"]
    check_membership(fit + validation, development_index())
    if {r["group_id"] for r in fit} & {r["group_id"] for r in validation}:
        raise ValueError("Общая группа в обучении и валидации")
    if [r["id"] for r in validation] != frozen["validation_ids"]:
        raise ValueError("Состав внутренней валидации изменился")
    synthetic, _ = build(seed=seed)
    validate(synthetic)
    train = [harmonize_record(dict(row, split="train")) for row in rows]
    val_ids = {row["id"] for row in validation}
    return {
        "fit": [r for r in train if r["id"] not in val_ids] + synthetic,
        "validation": [dict(r, split="validation") for r in train if r["id"] in val_ids],
        "final": train + synthetic,
    }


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


def prepare(parts, out):
    if out.exists():
        raise FileExistsError(f"Выберите новый каталог для данных: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    protocol = load(PROTOCOL)
    manifest = {}
    with TemporaryDirectory(dir=out.parent) as tmp:
        for name, rows in parts.items():
            filename = f"{name}.jsonl"
            path = Path(tmp) / filename
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=name != "pii_bench"))
                    stream.write("\n")
            manifest[name] = {"documents": len(rows), "sha256": digest(path)}
            if name != "pii_bench":
                manifest[name]["redmadrobot_groups"] = len(
                    {r["group_id"] for r in rows if r["source"] == "redmadrobot"}
                )
                manifest[name]["synthetic"] = sum(r["source"] == "synthetic_v3" for r in rows)
            expected = (
                protocol["pii_bench"] if name == "pii_bench" else protocol["development"][name]
            )
            if manifest[name] != expected:
                raise ValueError(f"Изменилась выборка: {name}")
            print(filename, manifest[name])
        write_json(Path(tmp) / "manifest.json", manifest)
        Path(tmp).rename(out)


def main():
    parser = argparse.ArgumentParser(description="Подготовка выборок для ДЗ №3")
    parser.add_argument("--scope", choices=("development", "evaluation"), default="development")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.scope == "development":
        parts = training_parts(DEVELOPMENT / "opt_train.jsonl")
    else:
        from scripts.data.normalize import normalize_sources

        rows, _ = normalize_sources(args.source_dir, scope="evaluation")
        parts = {"pii_bench": [evaluation_row(row) for row in rows]}
    prepare(parts, args.out or ROOT / "data/processed/hw3" / args.scope)


if __name__ == "__main__":
    main()
