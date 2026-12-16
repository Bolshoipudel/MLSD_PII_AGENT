import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.hw3 import evaluate
from experiments.hw3.artifacts import EXPERIMENT, PROTOCOL, digest, write_json
from experiments.hw3.prepare import VALIDATION, check_membership, development_index
from experiments.hw3.score import metrics, replay, split_counts
from experiments.hw3.train import check_training_rows, training_records
from scripts.data.sources import ROOT
from src.pii_improver.detector.common import HERE, load


def example(identifier, split, entity_type="PERSON"):
    return {
        "id": identifier,
        "split": split,
        "domain": "S-BANK" if split == "domain" else "EMAIL",
        "text": "А Б",
        "label_scope": [entity_type],
        "entities": [{"type": entity_type, "start": 0, "end": 1}],
    }


def setup_evaluation(root, gold, dataset):
    data = root / "gold.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in gold))
    base, trained = root / "base", root / "run/checkpoints/final"
    for folder in (base, trained):
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_bytes(folder.name.encode())
        (folder / "tokenizer.json").write_text("{}")
    base_hash = digest(base / "model.safetensors")
    protocol = load(PROTOCOL)
    protocol["base_files_sha256"] = {
        "model.safetensors": base_hash,
        "tokenizer.json": digest(base / "tokenizer.json"),
    }
    protocol[dataset]["sha256"] = digest(data)
    write_json(root / "protocol.json", protocol)
    write_json(
        root / "run/checkpoint.json",
        {
            "stage": "final",
            "smoke": False,
            "train_sha256": protocol["development"]["final"]["sha256"],
            "base_weights_sha256": base_hash,
            "policy_sha256": protocol["policy_sha256"],
            "weights_sha256": digest(trained / "model.safetensors"),
        },
    )
    return data, base, trained, root / "evaluation", "cpu"


class GuardExperimentTest(unittest.TestCase):
    def test_published_results_use_matching_inputs_and_weights(self):
        protocol = load(PROTOCOL)
        results = EXPERIMENT / "results"
        for dataset, stage in (("validation", "fit"), ("golden", "final"), ("pii_bench", "final")):
            checkpoint = load(results / f"{stage}.json")
            report = load(results / f"{dataset}.json")
            inputs = protocol["development"] if dataset == "validation" else protocol
            self.assertEqual(report["dataset"], dataset)
            self.assertEqual(report["documents"], inputs[dataset]["documents"])
            self.assertEqual(report["data_sha256"], inputs[dataset]["sha256"])
            self.assertEqual(report["trained_weights_sha256"], checkpoint["weights_sha256"])
            self.assertFalse(checkpoint["smoke"])
            self.assertEqual(checkpoint["stage"], stage)
            self.assertEqual(checkpoint["total_epochs"], 3)
            for record in (checkpoint, report):
                self.assertEqual(record["train_sha256"], protocol["development"][stage]["sha256"])
                self.assertEqual(record["policy_sha256"], protocol["policy_sha256"])
                self.assertEqual(
                    record["base_weights_sha256"],
                    protocol["base_files_sha256"]["model.safetensors"],
                )
            replay(report)

    def test_published_pii_bench_keeps_both_complete_slices(self):
        results = EXPERIMENT / "results"
        report = load(results / "pii_bench.json")
        audit = load(results / "benchmark_audit.json")
        eda = load(ROOT / "eda/evaluation_summary.json")
        self.assertEqual(report["split_sizes"], eda["checks"]["sizes"])
        self.assertEqual(report["predictions_sha256"], audit["predictions_sha256"])
        self.assertEqual(
            audit["remaining_domain_documents"] + audit["matched_documents"]["domain"],
            report["split_sizes"]["domain"],
        )
        for stage in ("before", "after"):
            for name, summary in eda["parts"].items():
                score = report["metrics"][stage][name]
                self.assertEqual(score["tp"] + score["fn"], summary["spans"])
            subset = audit["domain_without_shared_templates"][stage]
            self.assertEqual(subset, metrics(subset["tp"], subset["fp"], subset["fn"]))

    def test_development_ids_and_groups_are_disjoint(self):
        index = development_index()
        ids = load(VALIDATION)["validation_ids"]
        val = set(ids)
        opt = {r["id"] for r in index["opt_train"]}
        golden = {r["id"] for r in index["golden"]}
        fit = opt - val
        self.assertEqual(len(ids), len(val))
        self.assertEqual((len(fit), len(val), len(golden)), (1575, 403, 863))
        self.assertTrue(val <= opt)
        self.assertFalse(opt & golden)
        groups = {r["id"]: r["group_id"] for part in index.values() for r in part}
        self.assertFalse({groups[k] for k in fit} & {groups[k] for k in val})
        self.assertFalse({groups[k] for k in opt} & {groups[k] for k in golden})
        protocol = load(PROTOCOL)["development"]
        for stage, count in (("fit", len(fit)), ("final", len(opt))):
            self.assertEqual(count + protocol[stage]["synthetic"], protocol[stage]["documents"])

    def test_relabeling_golden_as_train_is_rejected(self):
        index = development_index()
        row = dict(index["golden"][0], split="train", source="redmadrobot")
        with self.assertRaisesRegex(ValueError, "ID"):
            check_training_rows([row], "final")
        row["id"] = index["opt_train"][0]["id"]
        with self.assertRaisesRegex(ValueError, "группа"):
            check_membership([row], index)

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
            args = setup_evaluation(root, gold, "pii_bench")
            out = args[3]
            with (
                patch.object(evaluate, "PROTOCOL", root / "protocol.json"),
                patch.object(evaluate, "predict", side_effect=[before, after]),
            ):
                evaluate.evaluate(*args)
            report = load(out / "comparison.json")
            self.assertEqual(report["metrics"]["before"]["all"], metrics(0, 1, 2))
            self.assertEqual(report["metrics"]["before"]["domain"], metrics(0, 1, 1))
            self.assertEqual(report["metrics"]["after"]["entity"], metrics(1, 0, 0))
            self.assertEqual(report["metrics"]["after"]["all"]["f2"], 1.0)
            self.assertEqual(report["metrics"]["before"]["sensitive"], metrics(0, 1, 1))
            self.assertEqual(report["domain_bootstrap"]["f2_delta_ci95"], [1.0, 1.0])
            replay(report)
            del report["metrics"]["after"]["domain"]
            with self.assertRaisesRegex(ValueError, "срез"):
                replay(report)
            for stage, expected in (("before", before), ("after", after)):
                self.assertEqual(evaluate.read_rows(out / f"guard_regex_{stage}.jsonl"), expected)
            with self.assertRaises(FileExistsError):
                evaluate.evaluate(*args)

    def test_final_weights_rejected_for_validation_and_smoke_weights_for_external(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, trained, _, _ = setup_evaluation(root, [], "pii_bench")
            protocol = load(root / "protocol.json")
            with self.assertRaisesRegex(ValueError, "fit"):
                evaluate.verify_checkpoint(trained, "validation", protocol)
            path = root / "run/checkpoint.json"
            path.write_text(json.dumps(dict(load(path), smoke=True)))
            with self.assertRaisesRegex(ValueError, "final"):
                evaluate.verify_checkpoint(trained, "pii_bench", protocol)

    def test_tokenizer_change_detected_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, trained, _, _ = setup_evaluation(root, [], "pii_bench")
            (trained / "tokenizer.json").write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "Токенизатор"):
                evaluate.verify_checkpoint(trained, "pii_bench", load(root / "protocol.json"))

    def test_policy_change_detected_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = setup_evaluation(root, [], "pii_bench")
            protocol = load(root / "protocol.json")
            protocol["policy_sha256"]["config.json"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "политика"):
                evaluate.verify_base(args[1], protocol)
            with self.assertRaisesRegex(ValueError, "final"):
                evaluate.verify_checkpoint(args[2], "pii_bench", protocol)

    def test_golden_returns_aggregates_only(self):
        gold = [example("secret-id", "golden", "EMAIL")]
        predictions = [{"id": gold[0]["id"], "entities": gold[0]["entities"]}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = setup_evaluation(root, gold, "golden")
            with (
                patch.object(evaluate, "PROTOCOL", root / "protocol.json"),
                patch.object(evaluate, "evaluation_rows", return_value=gold),
                patch.object(evaluate, "predict", return_value=predictions),
            ):
                evaluate.evaluate(*args)
            path = args[3] / "comparison.json"
            self.assertEqual(list(args[3].iterdir()), [path])
            self.assertNotIn("secret-id", path.read_text())
            self.assertEqual(load(path)["metrics"]["after"]["golden_5"], metrics(1, 0, 0))

    def test_undefined_metrics_and_inconsistent_aggregates(self):
        self.assertIsNone(metrics(0, 0, 0)["f2"])
        self.assertIsNone(metrics(0, 1, 0)["recall"])
        self.assertAlmostEqual(metrics(3, 1, 2)["f2"], 15 / 24)
        scores = {"domain": metrics(1, 0, 0), "entity": metrics(0, 1, 1), "all": metrics(1, 0, 0)}
        with self.assertRaisesRegex(ValueError, "Сумма"):
            replay({"metrics": {"before": scores}})

    def test_scoring_respects_scope_and_checks_ids(self):
        row = example("1", "domain")
        wrong_type = {"type": "EMAIL", "start": 0, "end": 1}
        self.assertEqual(
            split_counts([row], [{"id": "1", "entities": [wrong_type]}]), {"domain": [0, 0, 1]}
        )
        with self.assertRaises(ValueError):
            split_counts([row], [{"id": "2", "entities": []}])
