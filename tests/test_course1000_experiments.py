"""Guard Round4 course1000 experiment naming, config isolation, metrics and augmentation."""
from __future__ import annotations

import copy
import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


DEPENDENT_CONFIGS = (
    "e02_augment.yaml",
    "e03_tight_crop.yaml",
    "e04_hard_negative.yaml",
    "e06_seed42.yaml",
)


def _write_png(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="PNG")


def _install_new_dataset(root: Path) -> None:
    rows: list[dict[str, str]] = []
    groups: list[dict[str, object]] = []
    index = 0
    for split in ("train", "val", "test"):
        for label in ("wearing", "not_wearing"):
            index += 1
            uid = f"{split}_{label}"
            group = f"g{index}"
            relative = f"dataset/goggles/{split}/{label}/{uid}.png"
            image_path = root / relative
            _write_png(image_path, (index * 30 % 255, 40, 70))
            rows.append({
                "uid": uid,
                "key": f"key:{uid}",
                "split": split,
                "label": label,
                "group": group,
                "group_key": group,
                "sha256": sha256(image_path),
                "image": relative,
                "filename": image_path.name,
                "subtype": label,
            })
            groups.append({"group": group, "members": [uid]})
    (root / "dataset/goggles").mkdir(parents=True, exist_ok=True)
    manifest = root / "dataset/goggles/manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "dataset/goggles/groups.json", {"groups": groups})
    (root / "dataset/faces").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (root / "dataset/faces/images" / split).mkdir(parents=True, exist_ok=True)
        (root / "dataset/faces/labels" / split).mkdir(parents=True, exist_ok=True)
    (root / "dataset/faces/data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: face\n",
        encoding="utf-8",
    )
    (root / "dataset/originals/images").mkdir(parents=True, exist_ok=True)
    (root / "dataset/originals/sources.csv").write_text(
        "uid,source\n" + "".join(f"{row['uid']},synthetic\n" for row in rows),
        encoding="utf-8",
    )
    write_json(root / "dataset/originals/licenses.json", {"synthetic": True})
    write_json(root / "dataset/metadata/versions.json", {
        "schema_version": "dataset_versions_v1",
        "active": {"course1000": "course1000_v1_20261219"},
    })


def _make_e01_crops(root: Path, *, include_test: bool = False) -> Path:
    crop_root = root / experiments.CROPS / experiments.E01_BASELINE_NAME
    rows: list[dict[str, object]] = []
    counts = {"train": {"wearing": 0, "not_wearing": 0}, "val": {"wearing": 0, "not_wearing": 0}}
    specs = [
        ("train", "wearing", "source_0.png"),
        ("train", "not_wearing", "source_1.png"),
        ("val", "wearing", "source_2.png"),
        ("val", "not_wearing", "source_3.png"),
    ]
    if include_test:
        specs.append(("test", "wearing", "source_4.png"))
    for index, (split, label, name) in enumerate(specs):
        relative = f"crops/{split}/{label}/{Path(name).stem}.png"
        _write_png(crop_root / relative, (index * 40, 20, 30))
        if split in counts:
            counts[split][label] += 1
        rows.append({
            "split": split,
            "label": label,
            "source": name,
            "source_sha": "0" * 64,
            "group": index + 1,
            "subtype": label,
            "matched_faces": 1,
            "face_xyxy": [1, 1, 20, 20],
            "crop": relative,
        })
    write_json(crop_root / "crop_manifest.json", rows)
    write_json(crop_root / "crop_counts.json", counts)
    return crop_root


class E01BaselineDependencyTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        _install_new_dataset(self.root)
        for filename in (*DEPENDENT_CONFIGS, "e01_baseline.yaml"):
            source = project_path("configs/experiments/course1000") / filename
            destination = self.root / "configs/experiments/course1000" / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
        face = self.root / experiments.FACE_WEIGHTS
        face.parent.mkdir(parents=True, exist_ok=True)
        face.write_bytes(b"face-dummy")
        initial = self.root / experiments.INITIAL_WEIGHTS
        initial.parent.mkdir(parents=True, exist_ok=True)
        initial.write_bytes(b"initial-dummy")
        hard_source = self.root / "results/course1000_e01_baseline/formal/weights/best.pt"
        hard_source.parent.mkdir(parents=True, exist_ok=True)
        hard_source.write_bytes(b"e01-best-dummy")
        counts_patch = mock.patch.multiple(
            experiments,
            EXPECTED_TOTAL=6,
            EXPECTED_LABELS={"wearing": 3, "not_wearing": 3},
            EXPECTED_SPLITS={"train": 2, "val": 2, "test": 2},
            EXPECTED_SPLIT_LABELS={
                "train:wearing": 1, "train:not_wearing": 1,
                "val:wearing": 1, "val:not_wearing": 1,
                "test:wearing": 1, "test:not_wearing": 1,
            },
            EXPECTED_GROUPS=6,
        )
        counts_patch.start()
        self.addCleanup(counts_patch.stop)
        face_patch = mock.patch.object(experiments, "FACE_SHA", sha256(face))
        face_patch.start()
        self.addCleanup(face_patch.stop)

    def config_path(self, filename: str) -> Path:
        return self.root / "configs/experiments/course1000" / filename

    def test_preflight_requires_pinned_e01_baseline_and_binds_manifest_hash(self) -> None:
        for filename in DEPENDENT_CONFIGS:
            config_path = self.config_path(filename)
            name = experiments.validate_experiment_config(load_yaml(config_path), root=self.root)["name"]
            with self.subTest(filename=filename), self.assertRaisesRegex(
                FileNotFoundError, "prepare-e01-crops"
            ):
                experiments.preflight_plan(config_path, root=self.root)
            self.assertFalse((self.root / experiments.CROPS / name).exists())
            self.assertFalse((self.root / experiments.RESULTS / name).exists())

        base_root = _make_e01_crops(self.root)
        base_manifest_sha = sha256(base_root / "crop_manifest.json")
        with mock.patch.object(experiments, "E01_BASELINE_MANIFEST_SHA256", base_manifest_sha):
            for filename in DEPENDENT_CONFIGS:
                config_path = self.config_path(filename)
                with self.subTest(filename=filename):
                    plan = experiments.preflight_plan(config_path, root=self.root)
                    self.assertEqual(plan["sha256"]["e01_base_crop_manifest"], base_manifest_sha)
                    self.assertFalse((self.root / experiments.CROPS / str(plan["name"])).exists())
                    self.assertFalse((self.root / experiments.RESULTS / str(plan["name"])).exists())
                    if filename in {"e04_hard_negative.yaml", "e06_seed42.yaml"}:
                        self.assertIn("hard_negative_source_model", plan["sha256"])

        tampered = json.loads((base_root / "crop_manifest.json").read_text(encoding="utf-8"))
        tampered[0]["face_xyxy"] = [2, 2, 20, 20]
        write_json(base_root / "crop_manifest.json", tampered)
        e02_config = self.config_path("e02_augment.yaml")
        with self.assertRaisesRegex(ValueError, "E01 baseline crop manifest SHA-256"):
            experiments.preflight_plan(e02_config, root=self.root)
        self.assertFalse((self.root / experiments.CROPS / "course1000_e02_augment").exists())
        self.assertFalse((self.root / experiments.RESULTS / "course1000_e02_augment").exists())

    def test_copy_and_tight_crops_refuse_non_train_val_before_writing(self) -> None:
        base_root = _make_e01_crops(self.root)
        clean_sha = sha256(base_root / "crop_manifest.json")
        with mock.patch.object(experiments, "E01_BASELINE_MANIFEST_SHA256", clean_sha):
            orphan = base_root / "crops/test/wearing/orphan.png"
            _write_png(orphan, (1, 2, 3))
            target = self.root / experiments.CROPS / "course1000_e02_copy_probe"
            record = experiments.copy_base_crops(base_root, target)
            self.assertEqual(sum(record["copied_files"].values()), 4)
            self.assertFalse((target / "crops/test/wearing/orphan.png").exists())
            self.assertTrue((target / "crops/train/wearing/source_0.png").is_file())
            self.assertEqual(
                (target / "crop_manifest.json").read_bytes(),
                (base_root / "crop_manifest.json").read_bytes(),
            )
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                experiments._hardlink_or_copy(
                    target / "crops/train/wearing/source_0.png",
                    target / "crops/train/wearing/source_0.png",
                )

        shutil.rmtree(base_root)
        poisoned_root = _make_e01_crops(self.root, include_test=True)
        poisoned_sha = sha256(poisoned_root / "crop_manifest.json")
        with mock.patch.object(experiments, "E01_BASELINE_MANIFEST_SHA256", poisoned_sha):
            poisoned_target = self.root / experiments.CROPS / "course1000_e02_copy_probe_poisoned"
            with self.assertRaisesRegex(ValueError, "refusing non-train/val"):
                experiments.copy_base_crops(poisoned_root, poisoned_target)
            self.assertFalse(poisoned_target.exists())

            tight_target = self.root / experiments.CROPS / "course1000_e03_tight_probe"
            with self.assertRaisesRegex(ValueError, "refusing non-train/val"):
                experiments.prepare_tight_crops(
                    poisoned_root,
                    tight_target,
                    self.root / experiments.DATA,
                    experiments.TIGHT_DEFAULTS,
                    base=self.root,
                )
            self.assertFalse(tight_target.exists())

            e02_config = self.config_path("e02_augment.yaml")
            e02_name = experiments.validate_experiment_config(load_yaml(e02_config), root=self.root)["name"]
            with self.assertRaisesRegex(ValueError, "refusing non-train/val"):
                experiments.preflight_plan(e02_config, root=self.root)
            self.assertFalse((self.root / experiments.CROPS / e02_name).exists())
            self.assertFalse((self.root / experiments.RESULTS / e02_name).exists())

    def test_e07_merge_copies_only_declared_crops_and_refuses_non_train_val(self) -> None:
        base_root = _make_e01_crops(self.root)
        clean_sha = sha256(base_root / "crop_manifest.json")
        with mock.patch.object(experiments, "E01_BASELINE_MANIFEST_SHA256", clean_sha):
            orphan = base_root / "crops/test/wearing/orphan.png"
            _write_png(orphan, (9, 8, 7))
            target = self.root / experiments.CROPS / "course1000_r5_e07_merge_probe_s42"
            target.mkdir(parents=True)
            record = experiments.merge_base_crops_without_overwrite(base_root, target)
            self.assertEqual(sum(record["copied_files"].values()), 4)
            self.assertFalse((target / "crops/test/wearing/orphan.png").exists())
            self.assertTrue((target / "crops/train/wearing/source_0.png").is_file())
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                experiments.merge_base_crops_without_overwrite(base_root, target)

        shutil.rmtree(base_root)
        poisoned_root = _make_e01_crops(self.root, include_test=True)
        poisoned_sha = sha256(poisoned_root / "crop_manifest.json")
        with mock.patch.object(experiments, "E01_BASELINE_MANIFEST_SHA256", poisoned_sha):
            poisoned_target = self.root / experiments.CROPS / "course1000_r5_e07_merge_poisoned_s42"
            poisoned_target.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "refusing non-train/val"):
                experiments.merge_base_crops_without_overwrite(poisoned_root, poisoned_target)
            self.assertEqual(list(poisoned_target.iterdir()), [])

    def test_hard_negative_source_must_resolve_exactly_to_e01_baseline_checkpoint(self) -> None:
        raw = load_yaml(self.config_path("e04_hard_negative.yaml"))
        for bad_source in (
            "fake_results/course1000_e01_baseline/formal/weights/best.pt",
            "results/course1000_e01_baseline/formal/weights/best.pt.bak",
            str(self.root / "other/results/course1000_e01_baseline/formal/weights/best.pt"),
        ):
            spoof = copy.deepcopy(raw)
            spoof["hard_negative"]["source_model"] = bad_source
            with self.subTest(source=bad_source), self.assertRaisesRegex(ValueError, "E01 baseline checkpoint"):
                experiments.validate_experiment_config(spoof, root=self.root)
        valid = experiments.validate_experiment_config(raw, root=self.root)
        self.assertEqual(
            valid["hard_negative"]["source_model"],
            "results/course1000_e01_baseline/formal/weights/best.pt",
        )

    def test_task1_e01_rebuild_command_is_explicitly_exposed(self) -> None:
        self.assertTrue(callable(getattr(experiments, "prepare_e01_baseline_crops", None)))
        self.assertIn("prepare-e01-crops", experiments.PREPARE_E01_COMMAND)


if __name__ == "__main__":
    unittest.main()
