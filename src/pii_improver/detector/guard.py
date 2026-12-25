from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from .common import check_spans, resolve
from .harmonize import harmonize_record

ADDRESS_COMPONENTS = {
    "country": "COUNTRY",
    "region": "REGION",
    "district": "DISTRICT",
    "city": "CITY",
    "street": "STREET",
    "building": "HOUSE",
    "unit": "HOUSE",
}


def windows(text, size, overlap):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= chunk overlap < chunk size")
    words = list(re.finditer(r"\S+", text))
    for start in range(0, len(words), size - overlap):
        selected = words[start : start + size]
        a, b = selected[0].start(), selected[-1].end()
        yield a, text[a:b]
        if start + size >= len(words):
            break


def decode_guard(text, result, labels, offset=0):
    if not isinstance(result, dict):
        raise ValueError("Guard result must be an object")  # noqa: TRY004
    if not result:
        return []
    output = []
    entities = result.get("entities")
    if not isinstance(entities, dict):
        raise ValueError("Guard must return an entities object with include_spans=True")  # noqa: TRY004
    for label, spans in entities.items():
        if label not in labels and label not in ADDRESS_COMPONENTS:
            raise ValueError(f"Unexpected Guard label: {label}")
        for item in spans:
            if not isinstance(item, dict) or not {"start", "end", "text"} <= item.keys():
                raise ValueError("Guard did not return native character offsets")
            if type(item["start"]) is not int or type(item["end"]) is not int:
                raise ValueError("Guard offsets must be integers")
            entity = {
                "start": item["start"] + offset,
                "end": item["end"] + offset,
                "type": labels[label][0] if label in labels else "ADDRESS",
                "text": item["text"],
                "confidence": float(item.get("confidence", 0)),
            }
            if label in ADDRESS_COMPONENTS:
                entity["component"] = ADDRESS_COMPONENTS[label]
            check_spans(text, [entity])
            output.append(entity)
    return output


def aggregate_addresses(text, spans, harmonize):
    entities = [dict(e, type=e.get("component", e["type"])) for e in resolve(spans)]
    record = {
        "id": "guard-prediction",
        "source": "redmadrobot",
        "split": "train",
        "text": text,
        "entities": entities,
        "label_scope": sorted({e["type"] for e in entities}),
    }
    return harmonize(record)["entities"]


@contextmanager
def guard_checkpoint(snapshot):
    import transformers

    snapshot = Path(snapshot)
    metadata = json.loads((snapshot / "tokenizer_config.json").read_text(encoding="utf-8"))
    if metadata.get("tokenizer_class") != "TokenizersBackend" or hasattr(
        transformers, "TokenizersBackend"
    ):
        yield snapshot
        return
    metadata["tokenizer_class"] = "PreTrainedTokenizerFast"
    extra = metadata.get("extra_special_tokens")
    if isinstance(extra, list):
        metadata.pop("extra_special_tokens")
        metadata["additional_special_tokens"] = list(
            dict.fromkeys([*metadata.get("additional_special_tokens", []), *extra])
        )
    with tempfile.TemporaryDirectory(prefix="guard-tokenizer-") as directory:
        local = Path(directory)
        for source in snapshot.iterdir():
            if source.name != "tokenizer_config.json":
                (local / source.name).symlink_to(
                    source.resolve(), target_is_directory=source.is_dir()
                )
        (local / "tokenizer_config.json").write_text(json.dumps(metadata), encoding="utf-8")
        yield local


class SourceSpanModel:
    def __init__(self, model):
        self.model = model
        self.repairs = Counter()

    def extract_entities(self, text, *args, **kwargs):
        result = self.model.extract_entities(text, *args, **kwargs)
        if not isinstance(result, dict) or not isinstance(result.get("entities"), dict):
            return result
        normalized = text if text.endswith((".", "!", "?")) else text + "."
        entities = {}
        for label, spans in result["entities"].items():
            entities[label] = []
            for item in spans:
                if not isinstance(item, dict):
                    entities[label].append(item)
                    continue
                start, end = item.get("start"), item.get("end")
                if (
                    normalized != text
                    and type(start) is int
                    and type(end) is int
                    and 0 <= start < end == len(normalized)
                    and item.get("text") == normalized[start:end]
                ):
                    if start == len(text):
                        self.repairs["dropped_synthetic_only"] += 1
                        continue
                    item = dict(item, end=len(text), text=text[start:])
                    self.repairs["trimmed_synthetic_suffix"] += 1
                entities[label].append(item)
        return dict(result, entities=entities)


class GuardDetector:
    def __init__(self, config, *, local_snapshot=None, allow_download=False, repair_offsets=True):
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "0"):
            raise ValueError("Unset PYTORCH_ENABLE_MPS_FALLBACK; CPU fallback is forbidden")
        import torch
        from gliner2 import AutoExtractor
        from huggingface_hub import snapshot_download

        self.config, self.torch = config, torch
        device = config.get("device", "cpu")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable; choose a supported device explicitly")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; choose a supported device explicitly")
        if local_snapshot is None:
            local_snapshot = snapshot_download(
                repo_id=config["guard"]["model"],
                revision=config["guard"]["revision"],
                local_files_only=not allow_download,
                ignore_patterns=["best/**", "final/**", "checkpoint-*/**", "*.png", "*.md"],
            )
        self.snapshot = Path(local_snapshot)
        with guard_checkpoint(self.snapshot) as checkpoint:
            model = AutoExtractor.from_pretrained(str(checkpoint), local_files_only=True)
        model.strict_extraction = True
        model.float().to(device).eval()
        if any(p.device.type != device for p in model.parameters()):
            raise RuntimeError("Guard is not entirely on the requested device")
        self.model = SourceSpanModel(model) if repair_offsets else model
        self.harmonize = harmonize_record

    def synchronize(self):
        device = self.config.get("device", "cpu")
        if device == "mps":
            self.torch.mps.synchronize()
        elif device == "cuda":
            self.torch.cuda.synchronize()

    def infer(self, text):
        config, guard = self.config, self.config["guard"]
        descriptions = {key: value[1] for key, value in config["labels"].items()}
        descriptions.update(
            {
                key: f"The {key.replace('_', ' ')} component of a postal address."
                for key in ADDRESS_COMPONENTS
            }
        )
        proposals = []
        for offset, chunk in windows(text, guard["chunk_words"], guard["chunk_overlap"]):
            with self.torch.inference_mode():
                result = self.model.extract_entities(
                    chunk,
                    descriptions,
                    threshold=guard["threshold"],
                    include_spans=True,
                    include_confidence=True,
                    max_len=len(chunk) + 1,
                )
            proposals.extend(decode_guard(text, result, config["labels"], offset))
        raw = resolve(proposals)
        return raw, aggregate_addresses(text, proposals, self.harmonize)

    def predict(self, text):
        return self.infer(text)[1]

    def explain(self, text):
        raw, processed = self.infer(text)
        return {"combined": processed, "raw": raw, "ner": processed, "rules": []}
