import argparse
import hashlib
import json
import sys
from pathlib import Path

from .common import HERE, load
from .guard import GuardDetector
from .hybrid import HybridDetector
from .rules import RegexDetector


def main():
    parser = argparse.ArgumentParser(description="Поиск ПД в тексте из stdin")
    parser.add_argument("--variant", choices=("baseline", "finetuned"), default="baseline")
    parser.add_argument("--checkpoint", type=Path, help="Каталог с весами и токенизатором")
    parser.add_argument(
        "--weights-manifest", type=Path, help="checkpoint.json собственного обучения"
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    config = load(HERE / "config.json")
    snapshot = args.checkpoint
    if args.weights_manifest and args.variant != "finetuned":
        parser.error("--weights-manifest используется только с --variant finetuned")
    if args.variant == "finetuned" and not snapshot:
        parser.error("Для finetuned нужен --checkpoint с весами дообученного Guard")
    if not snapshot:
        from huggingface_hub import snapshot_download

        guard = config["guard"]
        snapshot = Path(
            snapshot_download(
                guard["model"],
                revision=guard["revision"],
                ignore_patterns=["best/**", "final/**", "checkpoint-*/**"],
            )
        )
    expected = (
        load(args.weights_manifest or HERE.parents[2] / "experiments/hw3" / "checkpoint.json")[
            "weights_sha256"
        ]
        if args.variant == "finetuned"
        else load(HERE.parents[2] / "experiments/hw3" / "training-manifest.json")[
            "base_weights_sha256"
        ]
    )
    weights = snapshot / "model.safetensors"
    if not weights.is_file():
        parser.error(f"Отсутствует файл {weights}")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            parser.error("SHA-256 весов отличается от манифеста")
    config["device"] = args.device
    model = HybridDetector(GuardDetector(config, local_snapshot=snapshot), RegexDetector())
    print(json.dumps(model.predict(sys.stdin.read()), ensure_ascii=False))


if __name__ == "__main__":
    main()
