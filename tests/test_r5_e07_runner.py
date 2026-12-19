"""Guard Round5 E07 runner integration: naming, train-only augmentation, preflight and test guard."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from scripts import course1000_experiments as experiments
from scripts import ds_training_io as ds_io
from scripts import r5_augment
from scripts import r5_preregistration as prereg
from src.common import dataset_config, dataset_fingerprint, load_yaml, project_path, sha256, write_json

E07_CONFIG = project_path("configs/experiments/course1000/e07_augment_r5.yaml")
E07_NAME = "course1000_r5_e07_augment_v1_s42"


def write_png(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    patch = np.random.default_rng(seed).integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", patch)
    if not ok:
        raise RuntimeError("png encode failed")
    path.write_bytes(encoded.tobytes())


def install_new_structure(root: Path, specs: list[tuple[str, str]]) -> tuple[Path, list[dict]]:
    rows: list[dict] = []
    groups: list[dict] = []
    for index, (split, label) in enumerate(specs):
        uid = f"{split}_{label}_{index}"
        group = f"g{index}"
        relative = f"dataset/goggles/{split}/{label}/{uid}.png"
        write_png(root / relative, 200 + index)
        rows.append({
            "uid": uid,
            "key": f"key:{uid}",
            "split": split,
            "label": label,
            "group": group,
            "group_key": group,
            "sha256": sha256(root / relative),
            "image": relative,
            "filename": Path(relative).name,
            "subtype": label,
        })
        groups.append({"group": group, "members": [uid]})
    manifest = root / "dataset/goggles/manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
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
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: face\n",
        encoding="utf-8",
    )
    (root / "dataset/originals/images").mkdir(parents=True, exist_ok=True)
    (root / "dataset/originals/sources.csv").write_text(
        "uid,source\n" + "".join(f"{row['uid']},synthetic\n" for row in rows),
        encoding="utf-8",
    )
    write_json(root / "dataset/metadata/versions.json", {
        "schema_version": "dataset_versions_v1",
        "active": {"course1000": "course1000_v1_20261219"},
    })
    return manifest, rows


def small_counts_patcher(total: int, labels: dict[str, int], splits: dict[str, int],
                         split_labels: dict[str, int], groups: int) -> mock._patch:
    return mock.patch.multiple(
        experiments,
        EXPECTED_TOTAL=total,
        EXPECTED_LABELS=labels,
        EXPECTED_SPLITS=splits,
        EXPECTED_SPLIT_LABELS=split_labels,
        EXPECTED_GROUPS=groups,
    )


def make_e01_crops(root: Path, specs: list[tuple[str, str]] | None = None) -> tuple[Path, list[dict]]:
    specs = specs or [
        ("train", "wearing"),
        ("train", "not_wearing"),
        ("val", "wearing"),
        ("val", "not_wearing"),
    ]
    crop_root = root / experiments.CROPS / "course1000_e01_baseline"
    rows: list[dict] = []
    counts = {"train": {"wearing": 0, "not_wearing": 0}, "val": {"wearing": 0, "not_wearing": 0}}
    for index, (split, label) in enumerate(specs):
        source_name = f"course1000_test_{index:04d}.jpg"
        relative = f"crops/{split}/{label}/{Path(source_name).stem}.png"
        write_png(crop_root / relative, seed=100 + index)
        counts[split][label] += 1
        rows.append({
            "split": split,
            "label": label,
            "source": source_name,
            "source_sha": "0" * 64,
            "group": index + 1,
            "subtype": label,
            "matched_faces": 1,
            "face_xyxy": [1, 1, 20, 20],
            "crop": relative,
        })
    write_json(crop_root / "crop_manifest.json", rows)
    write_json(crop_root / "crop_counts.json", counts)
    return crop_root, rows


class R5NamingAndConfigTests(unittest.TestCase):
    def test_r5_explicit_names_seed_suffix_and_old_names_compatibility(self) -> None:
        accepted = (
            E07_NAME,
            "course1000_r5_e07_augment_v1_s123",
            "course1000_r5_e07_augment_v1_s777",
            "course1000_r5_e09_hard_oof_v1_s42",
            "course1000_e01_baseline",
            "course1000_e06_seed123",
        )
        for name in accepted:
            with self.subTest(name=name):
                self.assertEqual(experiments.validate_experiment_name(name), name)
        rejected = (
            "auto",
            "debug",
            "course1000_e01_auto_debug",
            "course1000_e00_baseline",
            "course1000_r5_e07_augment_v1",
            "course1000_r5_e07_augment_v1_S42",
            "course1000_r5_e07_augment_v1_s042",
            "course1000_r5_e07_debug_s42",
            "course1000_r5_e07_bad name_s42",
            "course1000_r5_e08_crop_s42",
        )
        for name in rejected:
            with self.subTest(name=name), self.assertRaises(ValueError):
                experiments.validate_experiment_name(name)
        with self.assertRaisesRegex(ValueError, "E08"):
            experiments.validate_experiment_name("course1000_r5_e08_crop_s42")

    def test_e07_config_validates_r5_params_and_refuses_seed_or_mode_leaks(self) -> None:
        raw = load_yaml(E07_CONFIG)
        plan = experiments.validate_experiment_config(raw)
        self.assertEqual(plan["name"], E07_NAME)
        self.assertEqual(plan["seed"], 42)
        self.assertEqual(plan["augment"], r5_augment.R5_PHOTOSEM_DEFAULTS)
        self.assertEqual(plan["hard_negative"]["mode"], "none")
        self.assertEqual(plan["crop_geometry"], "production")
        self.assertEqual(plan["data"], experiments.DATA)

        seed123 = experiments.validate_experiment_config(
            raw, name_override="course1000_r5_e07_augment_v1_s123", seed_override=123
        )
        self.assertEqual(seed123["seed"], 123)
        with self.assertRaisesRegex(ValueError, "seed suffix"):
            experiments.validate_experiment_config(raw, name_override="course1000_r5_e07_augment_v1_s123")
        with self.assertRaisesRegex(ValueError, "seed suffix"):
            experiments.validate_experiment_config(raw, seed_override=123)
        with self.assertRaisesRegex(ValueError, "stage"):
            experiments.validate_experiment_config({**raw, "stage": "E09"})
        bad_cases = [
            {"augment": {**raw["augment"], "erasing": 0.1}},
            {"augment": {**raw["augment"], "unknown_param": 1}},
            {"augment": {**raw["augment"], "rotation_degrees": [-20.0, 20.0]}},
            {"crop_geometry": "tight_eye_v1"},
            {"hard_negative": {"mode": "e01_train_misclassification_oversample_v1"}},
        ]
        for change in bad_cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiments.validate_experiment_config({**raw, **change})
        with self.assertRaises(ValueError):
            experiments.validate_experiment_config({**raw, "name": "course1000_e02_augment"})
        with self.assertRaises(ValueError):
            experiments.validate_experiment_config({**raw, "augment": {"mode": "r5_photosem_v1"}}, seed_override=42, name_override="course1000_e02_augment")

    def test_existing_e01_to_e06_configs_keep_existing_behavior(self) -> None:
        config_dir = project_path("configs/experiments/course1000")
        expected = {
            "e01_baseline.yaml": ("course1000_e01_baseline", 42, "none", "none"),
            "e02_augment.yaml": ("course1000_e02_augment", 42, "offline_mild_v1", "none"),
            "e03_tight_crop.yaml": ("course1000_e03_tight_crop", 42, "none", "none"),
            "e04_hard_negative.yaml": ("course1000_e04_hard_negative", 42, "none", "e01_train_misclassification_oversample_v1"),
            "e06_seed42.yaml": ("course1000_e06_seed42", 42, "none", "e01_train_misclassification_oversample_v1"),
            "e06_seed123.yaml": ("course1000_e06_seed123", 123, "none", "e01_train_misclassification_oversample_v1"),
            "e06_seed777.yaml": ("course1000_e06_seed777", 777, "none", "e01_train_misclassification_oversample_v1"),
        }
        for filename, (name, seed, augment_mode, hard_mode) in expected.items():
            with self.subTest(filename=filename):
                plan = experiments.validate_experiment_config(load_yaml(config_dir / filename))
                self.assertEqual(plan["name"], name)
                self.assertEqual(plan["seed"], seed)
                self.assertEqual(plan["augment"]["mode"], augment_mode)
                self.assertEqual(plan["hard_negative"]["mode"], hard_mode)
                self.assertTrue(plan["test_usage"].startswith("sealed final acceptance"))
        # E00/E05 are evaluation-only configs, not training configs, before and after this change.
        for filename in ("e00_baseline.yaml", "e05_reverse_ablation.yaml"):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                experiments.validate_experiment_config(load_yaml(config_dir / filename))


class R5CropBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base_crops, self.base_rows = make_e01_crops(self.root)
        base_manifest_patch = mock.patch.object(
            experiments, "E01_BASELINE_MANIFEST_SHA256", sha256(self.base_crops / "crop_manifest.json")
        )
        base_manifest_patch.start()
        self.addCleanup(base_manifest_patch.stop)
        self.raw = load_yaml(E07_CONFIG)
        self.plan = experiments.validate_experiment_config(self.raw, root=self.root)
        self.val_sha_before = {
            row["crop"]: sha256(self.base_crops / row["crop"])
            for row in self.base_rows if row["split"] == "val"
        }

    def assert_base_val_untouched(self) -> None:
        self.assertEqual(
            {row["crop"]: sha256(self.base_crops / row["crop"]) for row in self.base_rows if row["split"] == "val"},
            self.val_sha_before,
        )

    def test_preflight_dry_run_is_zero_write_and_records_module_hashes(self) -> None:
        result = experiments.preflight_r5_augmentation(self.plan, root=self.root)
        target = self.root / experiments.CROPS / E07_NAME
        self.assertFalse(target.exists())
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["planned_copies"], 2)
        self.assertEqual(result["created_copies"], 0)
        self.assertEqual(result["records_count"], 2)
        self.assertEqual(result["val_files_checked"], 2)
        self.assertTrue(result["val_files_sha256_match"])
        self.assertEqual(result["counts"]["effective_if_combined_with_base"], {
            "train": {"wearing": 2, "not_wearing": 2},
            "val": {"wearing": 1, "not_wearing": 1},
        })
        hashes = experiments.module_sha256_map()
        for key in (
            "course1000_experiments_module",
            "goggles_training_module",
            "r5_augment_module",
            "r5_preregistration_module",
        ):
            self.assertIn(key, hashes)
            self.assertEqual(len(hashes[key]), 64)
        self.assert_base_val_untouched()

    def test_build_creates_train_only_aug_copies_and_preserves_val_bytes(self) -> None:
        target = self.root / experiments.CROPS / E07_NAME
        data_path, record = experiments.build_crops_for_plan(self.plan, target, root=self.root)
        self.assertEqual(data_path, target / "crops")
        val_dir = target / "crops" / "val"
        self.assertFalse(any(val_dir.rglob("*_aug*")))
        val_pngs = sorted(val_dir.rglob("*.png"))
        self.assertEqual(len(val_pngs), 2)
        for relative, digest in self.val_sha_before.items():
            self.assertEqual(sha256(target / relative), digest)
            self.assertEqual((target / relative).read_bytes(), (self.base_crops / relative).read_bytes())
        train_pngs = sorted((target / "crops" / "train").rglob("*.png"))
        self.assertEqual(len(train_pngs), 4)
        self.assertTrue((target / "crops/train/wearing/course1000_test_0000_aug1.png").is_file())
        self.assertTrue((target / "crops/train/not_wearing/course1000_test_0001_aug1.png").is_file())
        self.assertEqual((target / "crop_manifest.json").read_bytes(), (self.base_crops / "crop_manifest.json").read_bytes())
        augmentation = json.loads((target / "augmentation_manifest.json").read_text(encoding="utf-8"))
        counts = json.loads((target / "augmentation_counts.json").read_text(encoding="utf-8"))
        crop_counts = json.loads((target / "crop_counts.json").read_text(encoding="utf-8"))
        self.assertEqual(augmentation["schema_version"], "r5_augmentation_manifest_v1")
        self.assertEqual(augmentation["mode"], "r5_photosem_v1")
        self.assertTrue(augmentation["train_only"])
        self.assertTrue(augmentation["val_test_untouched"])
        self.assertEqual({row["split"] for row in augmentation["records"]}, {"train"})
        self.assertEqual(len(augmentation["records"]), 2)
        self.assertEqual(counts["effective_if_combined_with_base"], {
            "train": {"wearing": 2, "not_wearing": 2},
            "val": {"wearing": 1, "not_wearing": 1},
        })
        self.assertEqual(crop_counts, counts["effective_if_combined_with_base"])
        record_aug = record["augmentation"]
        self.assertEqual(record_aug["mode"], "r5_photosem_v1")
        self.assertTrue(record_aug["val_bytes_unchanged"])
        self.assertTrue(record_aug["val_files_sha256_match"])
        self.assertEqual(record_aug["augmentation_manifest_sha256"], sha256(target / "augmentation_manifest.json"))
        self.assertEqual(record_aug["augmentation_counts_sha256"], sha256(target / "augmentation_counts.json"))
        self.assertEqual(record["effective_crop_files"], {"train": 4, "val": 2})
        self.assertEqual(record["base_crops_merge"]["overwrote_existing"], False)
        self.assertEqual(record["effective_counts"], counts["effective_if_combined_with_base"])
        self.assertEqual(record["crop_manifest_sha256"], sha256(self.base_crops / "crop_manifest.json"))
        self.assertEqual(record["crop_manifest_sha256"], record_aug["base_crop_manifest_merged_sha256"])
        self.assert_base_val_untouched()

    def test_build_refuses_existing_target_without_overwriting(self) -> None:
        target = self.root / experiments.CROPS / E07_NAME
        target.mkdir(parents=True)
        sentinel = target / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            experiments.build_crops_for_plan(self.plan, target, root=self.root)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        self.assertFalse((target / "augmentation_manifest.json").exists())
        self.assertFalse((target / "crops").exists())


class PreflightPreregTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        make_e01_crops(self.root)
        self.manifest, self.rows = install_new_structure(self.root, [
            ("train", "wearing"), ("train", "not_wearing"),
            ("val", "wearing"), ("val", "not_wearing"),
            ("test", "wearing"), ("test", "not_wearing"),
        ])
        counts_patcher = small_counts_patcher(
            6, {"wearing": 3, "not_wearing": 3}, {"train": 2, "val": 2, "test": 2},
            {"train:wearing": 1, "train:not_wearing": 1, "val:wearing": 1,
             "val:not_wearing": 1, "test:wearing": 1, "test:not_wearing": 1},
            6,
        )
        counts_patcher.start()
        self.addCleanup(counts_patcher.stop)
        self.identity = ds_io.load_course1000_identity(self.root)
        self.face = self.root / experiments.FACE_WEIGHTS
        self.face.parent.mkdir(parents=True, exist_ok=True)
        self.face.write_bytes(b"face-dummy")
        self.initial = self.root / experiments.INITIAL_WEIGHTS
        self.initial.parent.mkdir(parents=True, exist_ok=True)
        self.initial.write_bytes(b"initial-dummy")
        self.config = self.root / "configs/experiments/course1000/e07_augment_r5.yaml"
        self.config.parent.mkdir(parents=True, exist_ok=True)
        self.config.write_bytes(E07_CONFIG.read_bytes())
        self.criteria = [
            {"metric": "end_to_end_correct", "operator": ">=", "value": 135, "split": "course1000_val", "denominator": 150},
            {"metric": "wearing_recall_tp", "operator": ">=", "value": 55, "split": "course1000_val", "denominator": 61},
            {"metric": "not_wearing_false_positive", "operator": "<=", "value": 4, "split": "course1000_val", "denominator": 89},
            {"metric": "coverage_decided", "operator": ">=", "value": 143, "split": "course1000_val", "denominator": 150},
        ]

    def make_prereg(self, filename: str, *, draft: bool = False) -> Path:
        path = self.root / filename
        extra = {"draft_only": True, "preregistration_status": "draft_test"} if draft else {
            "draft_only": False,
            "preregistration_status": "final_training_preregistration_frozen_before_training",
        }
        prereg.create_preregistration(
            path,
            base=self.root,
            experiment_name=E07_NAME,
            seed=42,
            config_path=self.config,
            data_version="course1000_v1_20261219",
            data_manifest_path=self.manifest,
            derived_training_manifest_path=self.root / "dataset/faces/data.yaml",
            source_frozen_manifest_sha256=sha256(self.root / "dataset/originals/sources.csv"),
            selected_criteria=self.criteria,
            initial_weights_path=experiments.INITIAL_WEIGHTS,
            created_at_beijing="2026-12-19T12:00:00+08:00",
            extra_fields={
                **extra,
                "goggles_groups_sha256": self.identity["goggles_groups_sha256"],
                "metadata_versions_sha256": self.identity["metadata_versions_sha256"],
                "structure_sha256": self.identity["structure_sha256"],
            },
            notes="unit test E07 training preregistration",
        )
        return path

    def test_preflight_requires_final_prereg_without_writing_dirs(self) -> None:
        with mock.patch.object(experiments, "FACE_SHA", sha256(self.face)):
            with self.assertRaisesRegex(ValueError, "preregistration"):
                experiments.preflight_plan(self.config, root=self.root, require_preregistration=True)
            self.assertFalse((self.root / experiments.RESULTS / E07_NAME).exists())
            self.assertFalse((self.root / experiments.CROPS / E07_NAME).exists())
            self.assertFalse((self.root / experiments.CROPS / "course1000_e01_baseline" / "augmentation_manifest.json").exists())

            plan = experiments.preflight_plan(self.config, root=self.root)
            self.assertEqual(plan["name"], E07_NAME)
            self.assertEqual(plan["augment"]["mode"], "r5_photosem_v1")
            self.assertEqual(plan["r5_augmentation_preflight"]["planned_copies"], 2)
            self.assertIn("r5_augment_module", plan["sha256"])
            self.assertIn("r5_preregistration_module", plan["sha256"])
            self.assertIn("ds_training_io_module", plan["sha256"])
            self.assertIn("goggles_manifest", plan["sha256"])
            self.assertIn("structure", plan["sha256"])
            self.assertIn("e01_base_crop_manifest", plan["sha256"])
            self.assertFalse((self.root / experiments.RESULTS / E07_NAME).exists())
            self.assertFalse((self.root / experiments.CROPS / E07_NAME).exists())

            draft = self.make_prereg("draft.json", draft=True)
            with self.assertRaisesRegex(ValueError, "Draft"):
                experiments.preflight_plan(
                    self.config, root=self.root, preregistration_path=draft, require_preregistration=True
                )
            final = self.make_prereg("final.json")
            bound = experiments.preflight_plan(
                self.config, root=self.root, preregistration_path=final, require_preregistration=True
            )
            self.assertEqual(bound["sha256"]["preregistration"], sha256(final))
            self.assertEqual(bound["preregistration"]["sha256"], sha256(final))
            self.assertEqual(bound["preregistration"]["experiment_name"], E07_NAME)
            self.assertFalse(bound["preregistration"]["draft_only"])
            self.assertFalse((self.root / experiments.RESULTS / E07_NAME).exists())
            self.assertFalse((self.root / experiments.CROPS / E07_NAME).exists())


class EvaluationGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest, self.rows = install_new_structure(self.root, [
            ("val", "not_wearing"), ("test", "not_wearing"),
        ])
        counts_patcher = small_counts_patcher(
            2, {"not_wearing": 2}, {"val": 1, "test": 1},
            {"val:not_wearing": 1, "test:not_wearing": 1}, 2,
        )
        counts_patcher.start()
        self.addCleanup(counts_patcher.stop)
        self.config = self.root / "config_snapshot.yaml"
        self.config.write_text(f"name: {E07_NAME}\nseed: 42\n", encoding="utf-8")
        self.initial = self.root / "initial.pt"
        self.initial.write_bytes(b"initial-weights")
        self.weights = self.root / "candidate.pt"
        self.weights.write_bytes(b"candidate-weights")
        self.ledger = self.root / "test_ledger.jsonl"
        self.results_root = self.root / "results"
        self.criteria = [
            {"metric": "end_to_end_correct", "operator": ">=", "value": 1, "split": "course1000_val", "denominator": 1},
        ]

    def make_prereg(self, *, draft: bool = False, with_candidate: bool = True) -> Path:
        path = self.root / ("draft.json" if draft else "final.json")
        extra = {"draft_only": True, "preregistration_status": "draft"} if draft else {
            "draft_only": False,
            "preregistration_status": "final_training_preregistration",
        }
        prereg.create_preregistration(
            path,
            base=self.root,
            experiment_name=E07_NAME,
            seed=42,
            config_path=self.config,
            data_version="course1000_v1_20261219",
            data_manifest_path=self.manifest,
            derived_training_manifest_path=self.root / "dataset/faces/data.yaml",
            source_frozen_manifest_sha256=sha256(self.root / "dataset/originals/sources.csv"),
            selected_criteria=self.criteria,
            initial_weights_path=self.initial,
            candidate_weights_path=self.weights if with_candidate else None,
            created_at_beijing="2026-12-19T12:00:00+08:00",
            extra_fields=extra,
            notes="unit test evaluation guard",
        )
        return path

    @staticmethod
    def fake_predict(pipeline, content, *, resize_oversize=False):
        del pipeline, content, resize_oversize
        return ({
            "label": "not_wearing_goggles",
            "reason": "yolo_classified",
            "probabilities": {"not_wearing": 0.9, "wearing": 0.1},
            "elapsed_ms": 1.0,
            "device": "cpu",
            "face_box": [1, 2, 3, 4],
            "weights_sha256": "0" * 64,
            "face_weights_sha256": "0" * 64,
        }, False)

    def test_test_eval_blocked_without_prereg_and_ledger_untouched(self) -> None:
        out = self.root / "evals/eval_test_unregistered"
        with mock.patch("scripts.val.predict_validation_image", side_effect=self.fake_predict), \
                mock.patch("src.inference.goggles_yolo.create_inference_pipeline", return_value=object()):
            with self.assertRaisesRegex(ValueError, "preregistration"):
                experiments.run_evaluation(
                    self.weights,
                    split="test",
                    out_dir=out,
                    root=self.root,
                    ledger_path=self.ledger,
                    results_root=self.results_root,
                )
            self.assertFalse(out.exists())
            self.assertFalse(self.ledger.exists())
            draft = self.make_prereg(draft=True)
            with self.assertRaisesRegex(ValueError, "Draft"):
                experiments.run_evaluation(
                    self.weights,
                    split="test",
                    out_dir=out,
                    root=self.root,
                    preregistration_path=draft,
                    config_snapshot_path=self.config,
                    ledger_path=self.ledger,
                    results_root=self.results_root,
                )
            self.assertFalse(out.exists())
            self.assertFalse(self.ledger.exists())

    def test_test_eval_claims_once_then_refuses_duplicate(self) -> None:
        final = self.make_prereg()
        out = self.root / "evals/eval_test"
        with mock.patch("scripts.val.predict_validation_image", side_effect=self.fake_predict), \
                mock.patch("src.inference.goggles_yolo.create_inference_pipeline", return_value=object()):
            result = experiments.run_evaluation(
                self.weights,
                split="test",
                out_dir=out,
                root=self.root,
                preregistration_path=final,
                config_snapshot_path=self.config,
                ledger_path=self.ledger,
                results_root=self.results_root,
            )
            self.assertEqual(result["metrics"]["total"], 1)
            self.assertEqual(result["metrics"]["correct"], 1)
            self.assertEqual(result["meta"]["one_shot_test_guard"], "claim_test_evaluation_enforced")
            self.assertEqual(result["meta"]["preregistration_sha256"], sha256(final))
            claim = result["meta"]["test_evaluation_claim"]
            self.assertEqual(claim["event"], "test_evaluation_claimed")
            self.assertTrue(claim["one_shot"])
            self.assertFalse(claim["test_used_for_selection"])
            self.assertTrue((out / "metrics.json").is_file())
            ledger_lines = self.ledger.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(ledger_lines), 1)
            second_out = self.root / "evals/eval_test_second"
            with self.assertRaisesRegex(ValueError, "already recorded once"):
                experiments.run_evaluation(
                    self.weights,
                    split="test",
                    out_dir=second_out,
                    root=self.root,
                    preregistration_path=final,
                    config_snapshot_path=self.config,
                    ledger_path=self.ledger,
                    results_root=self.results_root,
                )
            self.assertFalse(second_out.exists())
            self.assertEqual(self.ledger.read_text(encoding="utf-8").splitlines(), ledger_lines)

    def test_val_eval_is_not_ledger_gated_and_records_optional_prereg_sha(self) -> None:
        final = self.make_prereg()
        out = self.root / "evals/eval_val"
        with mock.patch("scripts.val.predict_validation_image", side_effect=self.fake_predict), \
                mock.patch("src.inference.goggles_yolo.create_inference_pipeline", return_value=object()):
            result = experiments.run_evaluation(
                self.weights,
                split="val",
                out_dir=out,
                root=self.root,
                preregistration_path=final,
                config_snapshot_path=self.config,
                ledger_path=self.ledger,
                results_root=self.results_root,
            )
            self.assertEqual(result["metrics"]["total"], 1)
            self.assertEqual(result["meta"]["one_shot_test_guard"], "not_required_for_val")
            self.assertEqual(result["meta"]["preregistration_sha256"], sha256(final))
            self.assertIsNone(result["meta"]["test_evaluation_claim"])
            self.assertTrue((out / "metrics.json").is_file())
            self.assertFalse(self.ledger.exists())


class E01BaselinePrepareTests(unittest.TestCase):
    """Guard the explicit deterministic E01 baseline crop rebuild used by E07."""

    NEW_NAME = "course1000_r5_e07_augment_verify_s42"

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        specs = [
            ("train", "wearing"),
            ("train", "not_wearing"),
            ("train", "not_wearing"),
            ("val", "wearing"),
            ("val", "not_wearing"),
            ("test", "wearing"),
            ("test", "not_wearing"),
        ]
        _manifest, dataset_rows = install_new_structure(self.root, specs)
        self.dataset_rows = dataset_rows
        self.crop_counts = {
            "train": {"wearing": 1, "not_wearing": 1},
            "val": {"wearing": 1, "not_wearing": 1},
        }
        self.row_counts = {
            "train": {"wearing": 1, "not_wearing": 2},
            "val": {"wearing": 1, "not_wearing": 1},
        }
        metadata_rows: list[dict[str, object]] = []
        for index, (split, label) in enumerate(specs[:5]):
            current = dataset_rows[index]
            has_crop = index != 2  # exercise a no-crop row (matched_faces=0)
            source = f"course1000_{index:04d}.jpg"
            metadata_rows.append({
                "source": source,
                "source_sha": current["sha256"],
                "split": split,
                "label": label,
                "group": index + 1,
                "reference_head": None,
                "subtype": label,
                "matched_faces": 1 if has_crop else 0,
                "face_xyxy": [5, 5, 30, 30] if has_crop else None,
                "crop": (
                    f"crops/{split}/{label}/{Path(source).stem}.png" if has_crop else None
                ),
            })
        self.e01_rows = [
            {field: row[field] for field in experiments.CROP_MANIFEST_FIELDS}
            for row in metadata_rows
        ]
        self.expected_manifest_bytes = (
            json.dumps(self.e01_rows, ensure_ascii=False, indent=2)
            .replace("\n", "\r\n")
            .encode("utf-8")
        )
        self.expected_manifest_sha = hashlib.sha256(self.expected_manifest_bytes).hexdigest()
        self.expected_counts_bytes = (
            json.dumps(self.crop_counts, ensure_ascii=False, indent=2)
            .replace("\n", "\r\n")
            .encode("utf-8")
        )
        self.expected_counts_sha = hashlib.sha256(self.expected_counts_bytes).hexdigest()
        self.expected_crop_rows = sum(1 for row in self.e01_rows if row["crop"])
        self.expected_train_crop_rows = sum(
            1 for row in self.e01_rows if row["split"] == "train" and row["crop"]
        )

        geometry_source = self.root / "src/inference/goggles_geometry.py"
        geometry_source.parent.mkdir(parents=True, exist_ok=True)
        geometry_source.write_bytes(project_path("src/inference/goggles_geometry.py").read_bytes())
        self.face = self.root / experiments.FACE_WEIGHTS
        self.face.parent.mkdir(parents=True, exist_ok=True)
        self.face.write_bytes(b"face-dummy")
        self.face_sha = sha256(self.face)
        self.initial = self.root / experiments.INITIAL_WEIGHTS
        self.initial.parent.mkdir(parents=True, exist_ok=True)
        self.initial.write_bytes(b"initial-dummy")
        self.config = self.root / "configs/experiments/course1000/e07_augment_r5.yaml"
        self.config.parent.mkdir(parents=True, exist_ok=True)
        self.config.write_bytes(E07_CONFIG.read_bytes())

        write_json(self.root / "dataset/metadata/derived_relations.json", {
            "schema": "test_derived_relations",
            "crop_geometry": {
                "geometry_name": "production",
                "evidence": {
                    "crop_manifest_sha256": self.expected_manifest_sha,
                    "crop_manifest_rows": len(self.e01_rows),
                    "crop_counts_sha256": self.expected_counts_sha,
                    "geometry_source_path": "src/inference/goggles_geometry.py",
                    "geometry_source_sha256": sha256(geometry_source),
                    "detector_weights_path": experiments.FACE_WEIGHTS,
                    "detector_weights_sha256": self.face_sha,
                },
                "crop_manifest_summary": {
                    "rows_total": len(self.e01_rows),
                    "splits": {"train": 3, "val": 2},
                    "rows_by_split_label": {
                        "train:wearing": 1,
                        "train:not_wearing": 2,
                        "val:wearing": 1,
                        "val:not_wearing": 1,
                    },
                    "rows_with_crop": self.expected_crop_rows,
                    "rows_without_crop": len(self.e01_rows) - self.expected_crop_rows,
                    "crop_counts": self.crop_counts,
                },
                "rows": metadata_rows,
            },
            "tif_to_png": [],
        })
        write_json(self.root / "results/course1000_e01_baseline/crop_build_record.json", {
            "experiment": "course1000_e01_baseline",
            "crop_manifest_sha256": self.expected_manifest_sha,
            "crop_manifest_rows": len(self.e01_rows),
            "effective_counts": self.crop_counts,
        })

    def patch_constants(self) -> mock._patch:
        return mock.patch.multiple(
            experiments,
            EXPECTED_TOTAL=7,
            EXPECTED_LABELS={"wearing": 3, "not_wearing": 4},
            EXPECTED_SPLITS={"train": 3, "val": 2, "test": 2},
            EXPECTED_SPLIT_LABELS={
                "train:wearing": 1,
                "train:not_wearing": 2,
                "val:wearing": 1,
                "val:not_wearing": 1,
                "test:wearing": 1,
                "test:not_wearing": 1,
            },
            EXPECTED_GROUPS=7,
            FACE_SHA=self.face_sha,
            E01_BASELINE_MANIFEST_SHA256=self.expected_manifest_sha,
            E01_BASELINE_MANIFEST_ROWS=len(self.e01_rows),
            E01_BASELINE_CROP_ROWS=self.expected_crop_rows,
            E01_BASELINE_COUNTS=self.crop_counts,
            E01_BASELINE_COUNTS_SHA256=self.expected_counts_sha,
        )

    def test_explicit_prepare_is_deterministic_and_preflight_is_zero_write(self) -> None:
        target = self.root / experiments.CROPS / experiments.E01_BASELINE_NAME
        old_paths = (
            "dataset/processed",
            "dataset/interim",
            "dataset/raw",
            "dataset/path_map.v1.json",
            "dataset/path_map.json",
        )
        with self.patch_constants():
            with self.assertRaisesRegex(FileNotFoundError, "prepare-e01-crops"):
                experiments.preflight_plan(self.config, root=self.root, name_override=self.NEW_NAME)
            self.assertFalse(target.exists())
            self.assertFalse((self.root / experiments.RESULTS / self.NEW_NAME).exists())
            self.assertFalse((self.root / experiments.CROPS / self.NEW_NAME).exists())
            for relative in old_paths:
                self.assertFalse((self.root / relative).exists())

            dry_run = experiments.prepare_e01_baseline_crops(root=self.root)
            self.assertTrue(dry_run["dry_run"])
            self.assertFalse(dry_run["created"])
            self.assertEqual(dry_run["manifest_sha256"], self.expected_manifest_sha)
            self.assertEqual(dry_run["counts"], self.crop_counts)
            self.assertEqual(dry_run["rows_total"], len(self.e01_rows))
            self.assertEqual(dry_run["rows_with_crop"], self.expected_crop_rows)
            self.assertEqual(dry_run["source_image_mapping"], {"display_sha256": 5})
            self.assertFalse(target.exists())
            self.assertFalse(target.parent.exists())

            written = experiments.prepare_e01_baseline_crops(root=self.root, execute=True)
            self.assertFalse(written["dry_run"])
            self.assertTrue(written["created"])
            self.assertEqual(written["crops_written"], self.expected_crop_rows)
            self.assertEqual(written["output_root"], str(target))
            self.assertTrue(target.is_dir())
            self.assertEqual((target / "crop_manifest.json").read_bytes(), self.expected_manifest_bytes)
            self.assertEqual((target / "crop_counts.json").read_bytes(), self.expected_counts_bytes)
            self.assertTrue((target / "crop_prepare_record.json").is_file())
            crop_paths = sorted(path.relative_to(target).as_posix() for path in (target / "crops").rglob("*.png"))
            self.assertEqual(len(crop_paths), self.expected_crop_rows)
            first = self.e01_rows[0]
            frame = cv2.imdecode(
                np.frombuffer((self.root / self.dataset_rows[0]["image"]).read_bytes(), np.uint8),
                cv2.IMREAD_COLOR,
            )
            self.assertIsNotNone(frame)
            from src.inference.goggles_geometry import eye_region_patch, square_pad_resize

            expected_patch = square_pad_resize(
                eye_region_patch(frame, tuple(int(value) for value in first["face_xyxy"]))
            )
            ok, encoded = cv2.imencode(".png", expected_patch)
            self.assertTrue(ok)
            self.assertEqual((target / str(first["crop"])).read_bytes(), encoded.tobytes())

            before_manifest = sha256(target / "crop_manifest.json")
            plan = experiments.preflight_plan(self.config, root=self.root, name_override=self.NEW_NAME)
            self.assertEqual(plan["name"], self.NEW_NAME)
            self.assertEqual(plan["sha256"]["e01_base_crop_manifest"], self.expected_manifest_sha)
            self.assertEqual(plan["r5_augmentation_preflight"]["planned_copies"], self.expected_train_crop_rows)
            self.assertEqual(plan["r5_augmentation_preflight"]["created_copies"], 0)
            self.assertFalse((self.root / experiments.RESULTS / self.NEW_NAME).exists())
            self.assertFalse((self.root / experiments.CROPS / self.NEW_NAME).exists())
            self.assertEqual(sha256(target / "crop_manifest.json"), before_manifest)
            for relative in old_paths:
                self.assertFalse((self.root / relative).exists())

            with self.assertRaisesRegex(ValueError, "preregistration"):
                experiments.preflight_plan(
                    self.config, root=self.root, name_override=self.NEW_NAME, require_preregistration=True
                )
            self.assertFalse((self.root / experiments.RESULTS / self.NEW_NAME).exists())
            with self.assertRaises(ValueError):
                experiments.preflight_plan(
                    self.config, root=self.root, name_override="course1000_r5_e07_debug_s42"
                )

            sentinel = target / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                experiments.prepare_e01_baseline_crops(root=self.root, execute=True)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(sha256(target / "crop_manifest.json"), before_manifest)

            existing_results = self.root / experiments.RESULTS / self.NEW_NAME
            existing_results.mkdir(parents=True)
            results_sentinel = existing_results / "keep.txt"
            results_sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                experiments.preflight_plan(self.config, root=self.root, name_override=self.NEW_NAME)
            self.assertEqual(results_sentinel.read_text(encoding="utf-8"), "keep")
            self.assertFalse((self.root / experiments.CROPS / self.NEW_NAME).exists())

    def test_prepare_rejects_sealed_split_tampering_and_unsafe_outputs_without_writing(self) -> None:
        target = self.root / experiments.CROPS / experiments.E01_BASELINE_NAME
        metadata_path = self.root / experiments.DERIVED_RELATIONS_REL
        original = json.loads(metadata_path.read_text(encoding="utf-8"))
        with self.patch_constants():
            sealed = json.loads(json.dumps(original))
            sealed["crop_geometry"]["rows"][0]["split"] = "test"
            write_json(metadata_path, sealed)
            with self.assertRaisesRegex(ValueError, "non-train/val"):
                experiments.prepare_e01_baseline_crops(root=self.root, execute=True)
            self.assertFalse(target.exists())

            write_json(metadata_path, original)
            tampered = json.loads(json.dumps(original))
            tampered["crop_geometry"]["rows"][0]["face_xyxy"] = [5, 5, 31, 30]
            write_json(metadata_path, tampered)
            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                experiments.prepare_e01_baseline_crops(root=self.root, execute=True)
            self.assertFalse(target.exists())

            write_json(metadata_path, original)
            with self.assertRaises(ValueError):
                experiments.prepare_e01_baseline_crops(
                    root=self.root, output_root="dataset/goggles/e01_baseline", execute=True
                )
            with self.assertRaises(ValueError):
                experiments.prepare_e01_baseline_crops(
                    root=self.root,
                    output_root=self.root / ".cache/dataset_work/temporary/e01_other",
                    execute=True,
                )
            self.assertFalse((self.root / ".cache/dataset_work/temporary/e01_other").exists())

            result = experiments.prepare_e01_baseline_crops(root=self.root, execute=True)
            self.assertTrue(result["created"])
            self.assertEqual(result["manifest_sha256"], self.expected_manifest_sha)
            self.assertFalse((self.root / "dataset/processed").exists())
            self.assertFalse((self.root / "dataset/interim").exists())
            self.assertFalse((self.root / "dataset/raw").exists())
            self.assertFalse((self.root / "dataset/path_map.v1.json").exists())


class R6ComboRecipeTests(unittest.TestCase):
    R6_CONFIG = project_path("configs/experiments/round6/r6_s1_combo_hn_photosem_s123.yaml")

    def test_r6_combo_config_requires_explicit_opt_in_and_r6_name(self) -> None:
        raw = load_yaml(self.R6_CONFIG)
        plan = experiments.validate_experiment_config(raw)
        self.assertEqual(plan["combo_recipe"], experiments.R6_COMBO_RECIPE)
        self.assertEqual(plan["augment"]["mode"], "r5_photosem_v1")
        self.assertEqual(plan["hard_negative"]["mode"], "e01_train_misclassification_oversample_v1")
        self.assertEqual(plan["stage"], "E12")
        self.assertEqual(plan["seed"], 123)

        without_combo = {key: value for key, value in raw.items() if key != "combo_recipe"}
        with self.assertRaisesRegex(ValueError, "Hard-negative ablation"):
            experiments.validate_experiment_config(without_combo)
        with self.assertRaisesRegex(ValueError, "Unknown combo_recipe"):
            experiments.validate_experiment_config({**raw, "combo_recipe": "bogus"})
        with self.assertRaisesRegex(ValueError, "_r6_"):
            experiments.validate_experiment_config(raw, name_override="course1000_r5_e12_combo_s123", seed_override=123)
        with self.assertRaisesRegex(ValueError, "r5_photosem_v1"):
            experiments.validate_experiment_config(
                {**raw, "augment": {"mode": "none"}}
            )
        with self.assertRaisesRegex(ValueError, "train-only hard-sample"):
            experiments.validate_experiment_config({**raw, "hard_negative": {"mode": "none"}})

    def test_r6_combo_build_augments_then_applies_train_only_oversampling(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_crops, base_rows = make_e01_crops(root)
            raw = load_yaml(self.R6_CONFIG)
            plan = experiments.validate_experiment_config(raw, root=root)
            target = root / experiments.CROPS / plan["name"]
            val_before = {
                row["crop"]: sha256(base_crops / row["crop"]) for row in base_rows if row["split"] == "val"
            }
            calls: list[tuple[Path, dict, Path]] = []

            def fake_oversampling(crop_root: Path, params: dict, *, source_model: Path) -> dict:
                calls.append((crop_root, dict(params), source_model))
                return {"mode": params["mode"], "created_extra_files": 0, "summary": {}, "params": dict(params)}

            with mock.patch.object(
                experiments, "E01_BASELINE_MANIFEST_SHA256", sha256(base_crops / "crop_manifest.json")
            ), mock.patch.object(experiments, "apply_hard_negative_oversampling", side_effect=fake_oversampling):
                data_path, record = experiments.build_crops_for_plan(plan, target, root=root)
            self.assertEqual(data_path, target / "crops")
            self.assertEqual(len(calls), 1)
            called_root, called_params, called_source = calls[0]
            self.assertEqual(called_root, target)
            self.assertEqual(called_params["mode"], "e01_train_misclassification_oversample_v1")
            self.assertEqual(
                called_source,
                (root / "results/course1000_e01_baseline/formal/weights/best.pt").resolve(),
            )
            self.assertEqual(record["combo_recipe"], experiments.R6_COMBO_RECIPE)
            self.assertEqual(record["hard_negative_application"]["mode"], "e01_train_misclassification_oversample_v1")
            for relative, digest in val_before.items():
                self.assertEqual(sha256(target / relative), digest)
                self.assertEqual((target / relative).read_bytes(), (base_crops / relative).read_bytes())
            self.assertTrue((target / "crops/train/wearing/course1000_test_0000_aug1.png").is_file())
            self.assertTrue((target / "crops/train/not_wearing/course1000_test_0001_aug1.png").is_file())


if __name__ == "__main__":
    unittest.main()
