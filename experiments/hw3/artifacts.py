"""Files shared by the standalone HW3 commands."""

import hashlib
import json
from pathlib import Path

from src.pii_improver.detector.common import HERE, load

EXPERIMENT = Path(__file__).resolve().parent
PROTOCOL = EXPERIMENT / "protocol.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_base(snapshot, protocol):
    for name in ("config.json", "rules.json"):
        data = (HERE / name).read_text(encoding="utf-8").encode()
        if hashlib.sha256(data).hexdigest() != protocol["policy_sha256"][name]:
            raise ValueError(f"Изменилась политика детектора: {name}")
    for name, expected in protocol["base_files_sha256"].items():
        if digest(snapshot / name) != expected:
            raise ValueError(f"Файл исходного Guard отличается от зафиксированного: {name}")
    return protocol["base_files_sha256"]["model.safetensors"]


def verify_trained(trained, stage, protocol):
    reference = load(trained.parent.parent / "checkpoint.json")
    if (
        reference["smoke"]
        or reference["stage"] != stage
        or reference["policy_sha256"] != protocol["policy_sha256"]
        or reference["train_sha256"] != protocol["development"][stage]["sha256"]
        or reference["base_weights_sha256"] != protocol["base_files_sha256"]["model.safetensors"]
        or reference["weights_sha256"] != digest(trained / "model.safetensors")
    ):
        raise ValueError(f"Нужны проверенные веса этапа {stage}")
    if digest(trained / "tokenizer.json") != protocol["base_files_sha256"]["tokenizer.json"]:
        raise ValueError("Токенизатор дообученной модели отличается от исходного")
    return reference


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
