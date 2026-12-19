"""Guard Round4 course1000 experiment naming, config isolation, metrics and augmentation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import course1000_experiments as experiments
from src.common import load_yaml, project_path, sha256, write_json


class ExperimentNameTests(unittest.TestCase):
    def test_explicit_names_accepted_and_auto_debug_rejected(self) -> None:
        for name in (
            "course1000_e01_baseline",
            "course1000_e02_augment",
            "course1000_e03_tight_crop",
            "course1000_e04_hard_negative",
            "course1000_e06_seed42",
        ):
            self.assertEqual(experiments.validate_experiment_name(name), name)
        for name in ("auto", "debug", "debug_001", "course1000_e01_auto_debug", "", "../escape", "CON", "course1000_e00_baseline"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                experiments.validate_experiment_name(name)

    def test_config_snapshots_validate_and_reject_data_or_variable_leaks(self) -> None:
        config_dir = project_path("configs/experiments/course1000")
        for filename in ("e01_baseline.yaml", "e02_augment.yaml", "e03_tight_crop.yaml", "e04_hard_negative.yaml"):
            raw = load_yaml(config_dir / filename)
            plan = experiments.validate_experiment_config(raw)
            self.assertTrue(plan["name"].startswith("course1000_e0"))
            self.assertEqual(plan["data"], experiments.DATA)
            self.assertIn("never used", plan["test_usage"])
        raw = load_yaml(config_dir / "e01_baseline.yaml")
        cases = [
            {"data": "dataset/processed/course300_20261216_yolo"},
            {"data": "dataset/interim/codebuddy1/round4/M4_train/test"},
            {"holdout": "dataset/processed/challenge200_m2_20261219"},
            {"source_frozen": "dataset/processed/challenge200_m2_20261219"},
            {"seed": "random"},
            {"device": "cpu"},
            {"face_weights": "weights/other.onnx"},
            {"crop_geometry": "tight_eye_v1", "augment": {"mode": "offline_mild_v1"}},
            {"hard_negative": {"mode": "e01_train_misclassification_oversample_v1", "source_model": "dataset/processed/challenge200_m2_20261219/x.pt"}},
        ]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiments.validate_experiment_config({**raw, **change})
        with self.assertRaises(ValueError):
            experiments.validate_experiment_config(raw, name_override="auto")
        overridden = experiments.validate_experiment_config(raw, name_override="course1000_e06_seed123", seed_override=123)
        self.assertEqual(overridden["name"], "course1000_e06_seed123")
        self.assertEqual(overridden["seed"], 123)


class IsolationAndRuleTests(unittest.TestCase):
    def test_rows_refuse_test_split_and_train_only_artifacts_refuse_val(self) -> None:
        experiments.assert_train_val_rows([{"split": "train"}, {"split": "val"}], "crop")
        with self.assertRaisesRegex(ValueError, "refusing non-train/val"):
            experiments.assert_train_val_rows([{"split": "train"}, {"split": "test"}], "crop")
        with self.assertRaisesRegex(ValueError, "train-only"):
            experiments.assert_train_val_rows([{"split": "train"}, {"split": "val"}], "augmentation manifest", train_only=True)
        experiments.assert_train_val_rows([{"split": "train"}], "augmentation manifest", train_only=True)

    def test_hard_negative_rule_prioritizes_train_false_positives(self) -> None:
        config = {"false_positive_copies": 3, "false_negative_copies": 2, "low_margin_threshold": 0.2, "low_margin_copies": 2}
        self.assertEqual(
            experiments.hard_negative_copies("not_wearing", "not_wearing", "wearing", 0.9, config),
            ("false_positive_hard_negative", 3),
        )
        self.assertEqual(
            experiments.hard_negative_copies("wearing", "wearing", "not_wearing", 0.1, config),
            ("false_negative_hard_positive", 2),
        )
        self.assertEqual(
            experiments.hard_negative_copies("not_wearing", "not_wearing", "not_wearing", 0.42, config),
            ("low_margin_train_sample", 2),
        )
        self.assertEqual(
            experiments.hard_negative_copies("not_wearing", "not_wearing", "not_wearing", 0.95, config),
            (None, 1),
        )

    def test_augmentation_changes_only_train_counts_and_is_deterministic(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        crop_root = root / "crop"
        rows = []
        counts = {"train": {"wearing": 0, "not_wearing": 0}, "val": {"wearing": 0, "not_wearing": 0}}
        for split, label, name in (
            ("train", "wearing", "train_a.png"),
            ("train", "not_wearing", "train_b.png"),
            ("val", "wearing", "val_a.png"),
            ("val", "not_wearing", "val_b.png"),
        ):
            path = crop_root / "crops" / split / label / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((224, 224, 3), 128, np.uint8)).save(path)
            counts[split][label] += 1
            rows.append({"split": split, "label": label, "source": name, "crop": f"crops/{split}/{label}/{name}"})
        write_json(crop_root / "crop_manifest.json", rows)
        write_json(crop_root / "crop_counts.json", counts)
        params = {**experiments.AUGMENT_DEFAULTS, "mode": "offline_mild_v1"}
        first = experiments.apply_offline_augmentation(crop_root, params, 42)
        self.assertEqual(first["created"], 2)
        manifest = json.loads((crop_root / "augmentation_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({row["split"] for row in manifest["records"]}, {"train"})
        updated = json.loads((crop_root / "crop_counts.json").read_text(encoding="utf-8"))
        self.assertEqual(updated["train"], {"wearing": 2, "not_wearing": 2})
        self.assertEqual(updated["val"], {"wearing": 1, "not_wearing": 1})
        self.assertTrue((crop_root / "crops/val/wearing/val_a.png").is_file())
        self.assertFalse((crop_root / "crops/val/wearing/val_a_aug1.png").exists())


class MetricsTests(unittest.TestCase):
    def test_decision_metrics_keep_denominators_and_errors(self) -> None:
        rows = [
            {"expected_label": "wearing", "predicted_role": "wearing", "reason": "yolo_classified"},
            {"expected_label": "wearing", "predicted_role": "unknown", "reason": "yolo_low_confidence"},
            {"expected_label": "not_wearing", "predicted_role": "not_wearing", "reason": "yolo_classified"},
            {"expected_label": "not_wearing", "predicted_role": "wearing", "reason": "yolo_classified"},
        ]
        metrics = experiments._decision_metrics(rows)
        self.assertEqual(metrics["total"], 4)
        self.assertEqual(metrics["correct"], 2)
        self.assertEqual(metrics["errors"], 2)
        self.assertEqual(metrics["accuracy"]["denominator"], 4)
        self.assertEqual(metrics["coverage"]["decided"], 3)
        self.assertEqual(metrics["wearing_positive"]["precision"]["tp_plus_fp"], 2)
        self.assertEqual(metrics["wearing_positive"]["recall"]["tp_plus_fn"], 2)
        self.assertEqual(metrics["not_wearing_false_positive_rate"]["false_positives"], 1)
        self.assertEqual(metrics["not_wearing_false_positive_rate"]["denominator"], 2)
        self.assertEqual(metrics["confusion_matrix"]["matrix"], [[1, 0, 1], [1, 1, 0]])
        self.assertEqual(metrics["reasons"]["yolo_low_confidence"], 1)

    def test_tight_eye_patch_is_inside_source_box_context_and_square_resized(self) -> None:
        frame = np.zeros((400, 400, 3), np.uint8)
        frame[100:300, 120:280] = 200
        box = (120, 100, 280, 300)
        production = __import__("src.inference.goggles_geometry", fromlist=["eye_region_patch"]).eye_region_patch(frame, box)
        tight = experiments.tight_eye_patch(frame, box, experiments.TIGHT_DEFAULTS)
        self.assertNotEqual(production.shape, tight.shape)
        self.assertLess(tight.shape[0], production.shape[0])
        crop = experiments.tight_eye_crop_patch(frame, box, experiments.TIGHT_DEFAULTS)
        self.assertEqual(crop.shape, (224, 224, 3))


if __name__ == "__main__":
    unittest.main()
