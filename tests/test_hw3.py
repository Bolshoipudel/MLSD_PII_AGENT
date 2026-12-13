import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.hw3 import evaluate
from experiments.hw3.artifacts import digest
from experiments.hw3.score import metrics, split_counts
from experiments.hw3.train import training_records
from src.pii_improver.detector.common import HERE, load


def example(identifier, split, entity_type="PERSON"):
    return {
        "id": identifier,
        "split": split,
        "text": "А Б",
        "label_scope": [entity_type],
        "entities": [{"type": entity_type, "start": 0, "end": 1}],
    }


class GuardExperimentTest(unittest.TestCase):
    def test_training_keeps_native_offsets_and_excludes_holdout(self):
        config = load(HERE / "config.json")
        row = example("train-1", "train")
        row["text"] = "А А"
        row["entities"][0].update(start=2, end=3)
        records, _ = training_records([row], config)
        self.assertEqual(
            records[0]["output"]["entities"], {"person": [{"text": "А", "start": 2, "end": 3}]}
        )
        with self.assertRaisesRegex(ValueError, "Only train"):
            training_records([dict(row, split="val")], config)

    def test_evaluation_publishes_both_predictions_and_strict_split_metrics(self):
        gold = [example("d", "domain"), example("e", "entity", "EMAIL")]
        before = [
            {"id": "d", "entities": [{"type": "PERSON", "start": 0, "end": 3}]},
            {"id": "e", "entities": []},
        ]
        after = [{"id": r["id"], "entities": r["entities"]} for r in gold]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "gold.jsonl"
            data.write_text("".join(json.dumps(r) + "\n" for r in gold))
            for name in ("base", "trained"):
                (root / name).mkdir()
                (root / name / "model.safetensors").write_bytes(name.encode())
            (root / "training-manifest.json").write_text(
                json.dumps(
                    {
                        "base_weights_sha256": digest(root / "base/model.safetensors"),
                        "data_manifest": {"redmadrobot_validation_sha256": "unused"},
                    }
                )
            )
            (root / "hivetrace-replay.json").write_text(json.dumps({"data_sha256": digest(data)}))
            out = root / "evaluation"
            args = data, root / "base", root / "trained", out, "cpu"
            with (
                patch.object(evaluate, "EXPERIMENT", root),
                patch.object(evaluate, "predict", side_effect=[before, after]),
            ):
                evaluate.evaluate(*args)
            report = load(out / "comparison.json")
            self.assertEqual(report["metrics"]["before"]["all"], metrics(0, 1, 2))
            self.assertEqual(report["metrics"]["before"]["domain"], metrics(0, 1, 1))
            self.assertEqual(report["metrics"]["after"]["entity"], metrics(1, 0, 0))
            self.assertEqual(report["metrics"]["after"]["all"]["f2"], 1.0)
            for stage, expected in (("before", before), ("after", after)):
                self.assertEqual(evaluate.read_rows(out / f"guard_regex_{stage}.jsonl"), expected)
            with self.assertRaises(FileExistsError):
                evaluate.evaluate(*args)

    def test_scoring_respects_scope_and_checks_ids(self):
        row = example("1", "domain")
        wrong_type = {"type": "EMAIL", "start": 0, "end": 1}
        self.assertEqual(
            split_counts([row], [{"id": "1", "entities": [wrong_type]}]), {"domain": [0, 0, 1]}
        )
        with self.assertRaises(ValueError):
            split_counts([row], [{"id": "2", "entities": []}])
