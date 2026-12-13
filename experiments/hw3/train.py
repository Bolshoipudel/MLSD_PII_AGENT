"""Fine-tune the initial Guard Uni on the HW3 training split."""

import argparse
import math
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from src.pii_improver.detector.common import HERE, check_spans, load
from src.pii_improver.detector.guard import GuardDetector, windows

from .artifacts import PROTOCOL, digest, read_rows, verify_base, write_json
from .prepare import VALIDATION, check_membership, development_index


def check_training_rows(rows, stage):
    if stage not in {"fit", "final"}:
        raise ValueError("Недопустимый этап обучения")
    index = development_index()
    red = [r for r in rows if r["source"] == "redmadrobot"]
    check_membership(red, index)
    expected = {r["id"] for r in index["opt_train"]}
    if stage == "fit":
        expected -= set(load(VALIDATION)["validation_ids"])
    if {r["id"] for r in red} != expected:
        raise ValueError("Состав Redmadrobot отличается от зафиксированного разбиения")
    if any(r["source"] not in {"redmadrobot", "synthetic_v3"} for r in rows):
        raise ValueError("Недопустимый источник обучения")


def training_records(rows, config, *, word_splitter=None, max_width=None):
    """Retain exact occurrences, scoped negatives and fully visible gold spans."""
    records = []
    labels = config["labels"]
    reverse = {value[0]: key for key, value in labels.items()}
    guard = config["guard"]
    seen_ids = set()
    excluded = Counter()
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Only train documents may enter the optimizer")
        if row["id"] in seen_ids:
            raise ValueError("Duplicate train document ID")
        seen_ids.add(row["id"])
        check_spans(row["text"], row["entities"])
        covered = set()
        intervals = set()
        for offset, text in windows(row["text"], guard["chunk_words"], guard["chunk_overlap"]):
            end = offset + len(text)
            # В обучении расширяем окно до границ сущности, чтобы не терять её часть.
            while True:
                intersecting = [
                    e for e in row["entities"] if e["start"] < end and offset < e["end"]
                ]
                expanded = (
                    min([offset, *(e["start"] for e in intersecting)]),
                    max([end, *(e["end"] for e in intersecting)]),
                )
                if expanded == (offset, end):
                    break
                offset, end = expanded
            intervals.add((offset, end))
        for offset, end in sorted(intervals):
            text = row["text"][offset:end]
            visible = [
                (i, e)
                for i, e in enumerate(row["entities"])
                if offset <= e["start"] < e["end"] <= end
            ]
            invalid_types = set()
            if word_splitter is not None:
                tokens = list(word_splitter(text))
                for _, entity in visible:
                    start, stop = entity["start"] - offset, entity["end"] - offset
                    selected = [t for t in tokens if start < t[2] and t[1] < stop]
                    if (
                        not selected
                        or selected[0][1] != start
                        or selected[-1][2] != stop
                        or (max_width is not None and len(selected) > max_width)
                    ):
                        invalid_types.add(entity["type"])
            # Для непредставимого спана исключаем весь тип в окне из функции потерь.
            active = set(row["label_scope"]) - invalid_types
            entities = {key: [] for key, value in labels.items() if value[0] in active}
            for i, entity in enumerate(row["entities"]):
                if entity["type"] not in row["label_scope"]:
                    raise ValueError("Gold entity outside annotation scope")
                if entity["type"] in active and offset <= entity["start"] < entity["end"] <= end:
                    entities[reverse[entity["type"]]].append(
                        {
                            "text": row["text"][entity["start"] : entity["end"]],
                            "start": entity["start"] - offset,
                            "end": entity["end"] - offset,
                        }
                    )
                    covered.add(i)
            if entities:
                records.append(
                    {
                        "input": text,
                        "output": {
                            "entities": entities,
                            "entity_descriptions": {key: labels[key][1] for key in entities},
                        },
                    }
                )
        excluded.update(e["type"] for i, e in enumerate(row["entities"]) if i not in covered)
    if not records:
        raise ValueError("No train windows")
    return records, {
        "excluded_gold_by_type": dict(excluded),
        "policy": "mask a type in a window if any gold is outside word boundaries/max_width",
    }


def train(data, snapshot, output, device, smoke):
    if output.exists():
        raise FileExistsError(f"Choose a new training output directory: {output}")
    reference = load(PROTOCOL)
    train_hash = digest(data)
    stages = {reference["development"][s]["sha256"]: s for s in ("fit", "final")}
    if train_hash not in stages:
        raise ValueError("Ожидается fit.jsonl или final.jsonl из opt_train и синтетики")
    stage = stages[train_hash]
    base_hash = verify_base(snapshot, reference)
    rows = read_rows(data)
    check_training_rows(rows, stage)
    config = dict(load(HERE / "config.json"), device=device)
    seed = reference["seed"]
    import torch
    from gliner2.processor import SamplingConfig

    if smoke:
        rows = rows[:2]
    torch.manual_seed(seed)
    guard = GuardDetector(config, local_snapshot=snapshot, repair_offsets=False)
    processor = guard.model.processor
    records, training_audit = training_records(
        rows, config, word_splitter=processor.word_splitter, max_width=guard.model.config.max_width
    )
    print(
        f"Train documents: {len(rows)}; windows: {len(records)}; audit: {training_audit}",
        flush=True,
    )
    # Сохраняем полную разметку и исходные названия типов.
    processor.sampling_config = SamplingConfig(
        synthetic_entity_label_prob=0,
        remove_entities_prob=0,
        remove_entity_prob=0,
        shuffle_entities=False,
    )
    # Проверяем длину каждого окна до обучения.
    for record in records:
        batch = processor.collate_fn_train(
            [(record["input"], record["output"])], max_len=len(record["input"]) + 1
        )
        limit = guard.model.encoder.config.max_position_embeddings
        if batch.input_ids.shape[-1] > limit:
            raise ValueError("Training schema/text exceeds encoder context; no silent truncation")

    from gliner2.training.trainer import ExtractorTrainer, TrainingConfig

    class DeviceTrainer(ExtractorTrainer):
        def _setup_device(self):
            self.device = torch.device(device)
            self.is_distributed = False
            self.model.float().to(self.device)

    options = TrainingConfig(
        output_dir=str(output / "checkpoints"),
        num_epochs=3,
        max_steps=1 if smoke else -1,
        batch_size=1,
        gradient_accumulation_steps=1 if smoke else 8,
        encoder_lr=1e-5,
        task_lr=5e-5,
        weight_decay=0.01,
        fp16=False,
        bf16=False,
        allow_tf32=False,
        float32_matmul_precision="highest",
        num_workers=0,
        pin_memory=False,
        eval_strategy="no",
        save_best=False,
        report_to_wandb=False,
        logging_steps=10,
        seed=seed,
        fused_optimizer=False,
        max_len=max(len(record["input"]) for record in records) + 1,
        strict_training=True,
        skip_step_errors=False,
        allow_invalid_samples=False,
    )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "stage": stage,
        "seed": seed,
        "base_checkpoint": config["guard"]["revision"],
        "policy_sha256": reference["policy_sha256"],
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cuda": torch.version.cuda if device == "cuda" else None,
        "python": platform.python_version(),
        "packages": {
            k: version(k) for k in ("gliner2", "torch", "transformers", "huggingface-hub")
        },
        "smoke": smoke,
        "train_sha256": train_hash,
        "base_weights_sha256": base_hash,
        "train_documents": len(rows),
        "train_windows": len(records),
        "max_width": guard.model.config.max_width,
        "trainable_parameters": sum(p.numel() for p in guard.model.parameters() if p.requires_grad),
        "training_audit": training_audit,
        "epochs": options.num_epochs,
        "batch_size": options.batch_size,
        "gradient_accumulation_steps": options.gradient_accumulation_steps,
        "encoder_lr": options.encoder_lr,
        "task_lr": options.task_lr,
        "weight_decay": options.weight_decay,
        "precision": "float32",
        "allow_tf32": False,
    }
    write_json(output / "manifest.json", dict(manifest, config=config))
    trainer = DeviceTrainer(guard.model, options)
    summary = trainer.train(train_data=records)
    steps = math.ceil(len(records) / (options.batch_size * options.gradient_accumulation_steps))
    expected_steps = 1 if smoke else steps * options.num_epochs
    if summary["total_steps"] != expected_steps or (
        not smoke and summary["total_epochs"] != options.num_epochs
    ):
        raise RuntimeError("Число шагов или эпох отличается от ожидаемого")
    checkpoint = output / "checkpoints/final"
    if not (checkpoint / "model.safetensors").is_file():
        raise RuntimeError(f"Training did not write a final checkpoint: {checkpoint}")
    # Валидация выполняется отдельно, тренер возвращает +inf.
    summary["best_metric"] = None
    if device == "cuda":
        summary["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated()
    write_json(output / "training_summary.json", summary)
    write_json(
        output / "checkpoint.json",
        {
            **manifest,
            "weights_sha256": digest(checkpoint / "model.safetensors"),
            "total_steps": summary["total_steps"],
            "total_epochs": summary["total_epochs"],
            "total_time_seconds": summary["total_time_seconds"],
            "peak_gpu_memory_bytes": summary.get("peak_gpu_memory_bytes"),
        },
    )
    print(f"Saved Guard: {checkpoint}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="fit.jsonl или final.jsonl")
    parser.add_argument("--base", type=Path, required=True, help="Initial local Guard Uni snapshot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="One optimizer step on two documents")
    args = parser.parse_args()
    train(args.data, args.base, args.out, args.device, args.smoke)


if __name__ == "__main__":
    main()
