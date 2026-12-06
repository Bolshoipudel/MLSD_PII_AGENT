"""Fine-tune the initial Guard Uni on the HW3 training split."""

import argparse
from collections import Counter
from pathlib import Path

from src.pii_improver.detector.common import HERE, check_spans, load
from src.pii_improver.detector.guard import GuardDetector, windows

from .artifacts import EXPERIMENT, digest, read_rows, write_json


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
            # Extend train-only windows at gold boundaries rather than train
            # the cut-off fragment as a negative. Inference windows stay fixed.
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
            # Omit the whole query for this type, preserving other scoped
            # labels. Unsupported gold must never become a negative example.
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
    reference = load(EXPERIMENT / "training-manifest.json")
    train_hash = digest(data)
    if train_hash != reference["data_manifest"]["train_sha256"]:
        raise ValueError("Training input differs from the published HW3 split")
    base_hash = digest(snapshot / "model.safetensors")
    if base_hash != reference["base_weights_sha256"]:
        raise ValueError("Expected the initial Guard Uni weights")
    rows = read_rows(data)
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
    # Disable synthetic schema renaming and random entity dropping.
    processor.sampling_config = SamplingConfig(
        synthetic_entity_label_prob=0,
        remove_entities_prob=0,
        remove_entity_prob=0,
        shuffle_entities=False,
    )
    # Preprocess all windows before optimizing; malformed records must fail.
    for record in records:
        batch = processor.collate_fn_train(
            [(record["input"], record["output"])], max_len=len(record["input"]) + 1
        )
        limit = guard.model.encoder.config.max_position_embeddings
        if batch.input_ids.shape[-1] > limit:
            raise ValueError("Training schema/text exceeds encoder context; no silent truncation")

    from gliner2.training.trainer import ExtractorTrainer, TrainingConfig

    class DeviceTrainer(ExtractorTrainer):
        # Upstream selects only CUDA/CPU. Explicitly honor the requested MPS.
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
    write_json(
        output / "manifest.json",
        {
            "seed": seed,
            "config": config,
            "device": device,
            "smoke": smoke,
            "train_sha256": train_hash,
            "base_weights_sha256": base_hash,
            "train_documents": len(rows),
            "train_windows": len(records),
            "training_audit": training_audit,
            "epochs": options.num_epochs,
            "batch_size": options.batch_size,
            "gradient_accumulation_steps": options.gradient_accumulation_steps,
            "encoder_lr": options.encoder_lr,
            "task_lr": options.task_lr,
            "precision": "float32",
            "allow_tf32": False,
        },
    )
    trainer = DeviceTrainer(guard.model, options)
    summary = trainer.train(train_data=records)
    if summary["total_steps"] < 1:
        raise RuntimeError("Training produced no optimizer steps")
    checkpoint = output / "checkpoints/final"
    if not (checkpoint / "model.safetensors").is_file():
        raise RuntimeError(f"Training did not write a final checkpoint: {checkpoint}")
    # No validation loss was measured, so upstream best_metric is +inf.
    summary["best_metric"] = None
    write_json(output / "training_summary.json", summary)
    write_json(
        output / "checkpoint.json", {"weights_sha256": digest(checkpoint / "model.safetensors")}
    )
    print(f"Saved Guard: {checkpoint}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared train.jsonl")
    parser.add_argument("--base", type=Path, required=True, help="Initial local Guard Uni snapshot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="One optimizer step on two documents")
    args = parser.parse_args()
    train(args.data, args.base, args.out, args.device, args.smoke)


if __name__ == "__main__":
    main()
