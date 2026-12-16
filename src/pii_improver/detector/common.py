import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = (
    "ADDRESS",
    "BIRTH_CERTIFICATE",
    "CREDIT_CARD",
    "CVC",
    "DRIVER_LICENSE",
    "EMAIL",
    "INN",
    "IP_ADDRESS",
    "KPP",
    "MILITARY_ID",
    "OGRN",
    "OGRNIP",
    "OMS",
    "PASSPORT",
    "PERSON",
    "PHONE",
    "SNILS",
    "TOKEN",
    "URL",
)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_spans(text, entities, labels=LABELS):
    for entity in entities:
        a, b = entity["start"], entity["end"]
        if (
            type(a) is not int
            or type(b) is not int
            or not 0 <= a < b <= len(text)
            or entity["type"] not in labels
        ):
            raise ValueError(f"Invalid span: {entity}")
        if "text" in entity and entity["text"] != text[a:b]:
            raise ValueError(f"Surface/offset mismatch: {entity}")


def overlaps(left, right):
    return left["start"] < right["end"] and right["start"] < left["end"]


def resolve(entities):
    accepted = []
    ranked = sorted(
        entities,
        key=lambda e: (
            -e.get("priority", 0),
            -e.get("confidence", 0),
            -(e["end"] - e["start"]),
            e["start"],
            e["type"],
            e.get("rule_id", ""),
        ),
    )
    for entity in ranked:
        if not any(overlaps(entity, other) for other in accepted):
            accepted.append(dict(entity))
    return sorted(accepted, key=lambda e: (e["start"], e["end"], e["type"]))


def fill_gaps(model, rules):
    return sorted(
        [*model, *(e for e in rules if not any(overlaps(e, m) for m in model))],
        key=lambda e: (e["start"], e["end"], e["type"]),
    )
