"""Guard Round5 E07 deterministic train-only r5_photosem_v1 augmentation."""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np

from scripts import r5_augment as augment


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_png(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(seed)
    patch = generator.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", patch)
    if not ok:
        raise RuntimeError("png encode failed")
    path.write_bytes(encoded.tobytes())


class AugmentationParamTests(unittest.TestCase):
    def test_defaults_match_r5_03_draft(self) -> None:
        defaults = augment.R5_PHOTOSEM_DEFAULTS
        self.assertEqual(defaults["mode"], "r5_photosem_v1")
        expected = {
            "copies_per_train_image": 1,
            "seed_from_training_seed": True,
            "seed": 42,
            "horizontal_flip_prob": 0.5,
            "rotation_degrees": [-8.0, 8.0],
            "scale": [0.90, 1.10],
            "contrast_alpha": [0.80, 1.20],
            "brightness_delta": [-30.0, 30.0],
            "grayscale_prob": 0.15,
            "color_cast_prob": 0.15,
            "color_cast_channel_gain": [0.90, 1.10],
            "blur_prob": 0.10,
            "blur_sigma": [0.20, 0.60],
            "jpeg_prob": 0.30,
            "jpeg_quality": [70, 95],
        }
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(defaults[key], value)
        self.assertIn("No erasing", defaults["semantic_guard"])
        validated = augment.validate_params({"rotation_degrees": [-6.0, 6.0]})
        self.assertEqual(validated["rotation_degrees"], [-6.0, 6.0])
        self.assertEqual(validated["grayscale_prob"], 0.15)

    def test_unsafe_or_invalid_params_are_rejected(self) -> None:
        bad_cases = [
            {"mode": "offline_mild_v1"},
            {"erasing": 0},
            {"erasing_prob": 0.1},
            {"random_erasing": True},
            {"occlusion_prob": 0.2},
            {"mosaic": 1},
            {"heavy_crop": 0.5},
            {"label_change": True},
            {"unknown_param": 1},
            {"copies_per_train_image": 0},
            {"copies_per_train_image": True},
            {"copies_per_train_image": 9},
            {"seed_from_training_seed": "yes"},
            {"seed": -1},
            {"horizontal_flip_prob": 1.1},
            {"grayscale_prob": -0.1},
            {"color_cast_prob": 2},
            {"rotation_degrees": [6, -6]},
            {"rotation_degrees": [-20, 20]},
            {"rotation_degrees": [0]},
            {"scale": [0.5, 1.2]},
            {"scale": [1.1, 0.9]},
            {"contrast_alpha": [0.1, 1.2]},
            {"brightness_delta": [-100, 100]},
            {"color_cast_channel_gain": [0.5, 1.1]},
            {"blur_prob": 1.5},
            {"blur_sigma": [0.0, 0.5]},
            {"jpeg_prob": 0.5, "jpeg_quality": [95, 70]},
            {"jpeg_quality": [40, 90]},
            {"jpeg_quality": [70.0, 95.0]},
            {"semantic_guard": ""},
        ]
        for change in bad_cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                augment.validate_params(change)
        with self.assertRaises(ValueError):
            augment.validate_params(["not", "mapping"])  # type: ignore[arg-type]

    def test_forced_transforms_are_recorded_and_deterministic(self) -> None:
        base = np.random.default_rng(7).integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
        used_a: list[dict] = []
        outputs: list[np.ndarray] = []
        for _ in range(2):
            patch, used = augment.augment_patch(base, np.random.default_rng(123), None)
            self.assertEqual(patch.shape, base.shape)
            self.assertEqual(patch.dtype, np.uint8)
            outputs.append(patch)
            used_a.append(used)
        self.assertTrue(np.array_equal(outputs[0], outputs[1]))
        self.assertEqual(used_a[0], used_a[1])
        for key in (
            "horizontal_flip", "rotation_degrees", "scale", "contrast_alpha", "brightness_delta",
            "color_cast", "color_cast_channel_gain", "grayscale", "blur_sigma", "jpeg_quality",
        ):
            self.assertIn(key, used_a[0])
        other, _ = augment.augment_patch(base, np.random.default_rng(124), None)
        self.assertFalse(np.array_equal(outputs[0], other))

        neutral = {
            "horizontal_flip_prob": 0.0,
            "rotation_degrees": [0.0, 0.0],
            "scale": [1.0, 1.0],
            "contrast_alpha": [1.0, 1.0],
            "brightness_delta": [0.0, 0.0],
            "color_cast_prob": 0.0,
            "grayscale_prob": 0.0,
            "blur_prob": 0.0,
            "jpeg_prob": 0.0,
        }
        gray, used = augment.augment_patch(
            base, np.random.default_rng(1), {**neutral, "grayscale_prob": 1.0}
        )
        self.assertTrue(used["grayscale"])
        self.assertTrue(np.array_equal(gray[:, :, 0], gray[:, :, 1]))
        self.assertTrue(np.array_equal(gray[:, :, 1], gray[:, :, 2]))

        casted, used = augment.augment_patch(
            base, np.random.default_rng(2), {**neutral, "color_cast_prob": 1.0}
        )
        self.assertTrue(used["color_cast"])
        self.assertEqual(len(used["color_cast_channel_gain"]), 3)
        self.assertTrue(all(0.80 <= gain <= 1.20 for gain in used["color_cast_channel_gain"]))
        self.assertFalse(used["grayscale"])

        blurred, used = augment.augment_patch(
            base, np.random.default_rng(3), {**neutral, "blur_prob": 1.0, "blur_sigma": [0.4, 0.4]}
        )
        self.assertEqual(used["blur_sigma"], 0.4)
        self.assertEqual(blurred.shape, base.shape)

        jpeg, used = augment.augment_patch(
            base, np.random.default_rng(4), {**neutral, "jpeg_prob": 1.0, "jpeg_quality": [70, 75]}
        )
        self.assertIn(used["jpeg_quality"], range(70, 76))
        self.assertEqual(jpeg.shape, base.shape)

        with self.assertRaises(ValueError):
            augment.augment_patch(np.zeros((10, 10), dtype=np.uint8), np.random.default_rng(1), None)
        with self.assertRaises(ValueError):
            augment.augment_patch(np.zeros((10, 10, 3), dtype=np.float32), np.random.default_rng(1), None)


class AugmentationApplyTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source_root = self.root / "source_crops"
        self.rows = []
        counts = {"train": {"wearing": 0, "not_wearing": 0}, "val": {"wearing": 0, "not_wearing": 0}}
        for index, (split, label, name) in enumerate((
            ("train", "wearing", "train_a.png"),
            ("train", "not_wearing", "train_b.png"),
            ("val", "wearing", "val_a.png"),
            ("val", "not_wearing", "val_b.png"),
        )):
            relative = f"crops/{split}/{label}/{name}"
            write_png(self.source_root / relative, seed=100 + index)
            counts[split][label] += 1
            self.rows.append({
                "split": split,
                "label": label,
                "source": name.replace(".png", ".jpg"),
                "source_sha": "0" * 64,
                "group": index + 1,
                "crop": relative,
            })
        self.manifest = self.source_root / "crop_manifest.json"
        self.manifest.write_text(json.dumps(self.rows, indent=2), encoding="utf-8")
        self.val_before = {
            row["crop"]: sha(self.source_root / row["crop"])
            for row in self.rows if row["split"] == "val"
        }

    def out(self, group: str, name: str = "course1000_r5_e07_augment_v1_s42") -> Path:
        return self.root / group / name

    def assert_val_untouched(self) -> None:
        self.assertEqual(
            {row["crop"]: sha(self.source_root / row["crop"]) for row in self.rows if row["split"] == "val"},
            self.val_before,
        )

    def test_dry_run_is_default_and_writes_nothing(self) -> None:
        destination = self.out("dry")
        result = augment.apply_r5_photosem_augmentation(self.manifest, destination, training_seed=42)
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["planned_copies"], 2)
        self.assertEqual(result["created"], 0)
        self.assertEqual(result["created_copies"], 0)
        self.assertIsNone(result["manifest_path"])
        self.assertIsNone(result["counts_path"])
        self.assertFalse(destination.exists())
        self.assertEqual(result["val_files_checked"], 2)
        self.assertEqual(result["val_combined_sha256_before"], result["val_combined_sha256_after"])
        self.assertEqual(result["counts"]["base"], {
            "train": {"wearing": 1, "not_wearing": 1},
            "val": {"wearing": 1, "not_wearing": 1},
        })
        self.assertEqual(result["counts"]["augmented"], {
            "train": {"wearing": 1, "not_wearing": 1},
            "val": {"wearing": 0, "not_wearing": 0},
        })
        self.assertTrue(all(record["split"] == "train" for record in result["records"]))
        self.assert_val_untouched()

    def test_execute_creates_only_train_copies_manifest_and_counts(self) -> None:
        destination = self.out("run1")
        result = augment.apply_r5_photosem_augmentation(
            self.manifest, destination, training_seed=42, dry_run=False
        )
        self.assertFalse(result["dry_run"])
        self.assertEqual(result["created"], 2)
        self.assertEqual(result["created_copies"], 2)
        self.assertTrue((destination / "crops/train/wearing/train_a_aug1.png").is_file())
        self.assertTrue((destination / "crops/train/not_wearing/train_b_aug1.png").is_file())
        self.assertFalse((destination / "crops/val").exists())
        self.assertFalse((destination / "crops/test").exists())
        self.assertEqual(
            sorted(path.relative_to(destination).as_posix() for path in destination.rglob("*.png")),
            ["crops/train/not_wearing/train_b_aug1.png", "crops/train/wearing/train_a_aug1.png"],
        )
        manifest = json.loads((destination / "augmentation_manifest.json").read_text(encoding="utf-8"))
        counts = json.loads((destination / "augmentation_counts.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], "r5_augmentation_manifest_v1")
        self.assertEqual(manifest["mode"], "r5_photosem_v1")
        self.assertEqual(manifest["split"], "train_only")
        self.assertTrue(manifest["train_only"])
        self.assertTrue(manifest["val_test_untouched"])
        self.assertEqual(manifest["experiment_name"], "course1000_r5_e07_augment_v1_s42")
        self.assertEqual(manifest["rng_seed"], 42)
        self.assertEqual(manifest["created_copies"], 2)
        self.assertEqual(manifest["planned_copies"], 2)
        self.assertEqual(len(manifest["records"]), 2)
        self.assertTrue(all(row["split"] == "train" for row in manifest["records"]))
        self.assertTrue(all(row["rng_seed"] == 42 for row in manifest["records"]))
        self.assertTrue(all("grayscale" in row["params"] and "color_cast" in row["params"] for row in manifest["records"]))
        self.assertEqual(manifest["counts"], counts)
        self.assertEqual(counts["effective_if_combined_with_base"], {
            "train": {"wearing": 2, "not_wearing": 2},
            "val": {"wearing": 1, "not_wearing": 1},
        })
        self.assertEqual(manifest["val_files_checked"], 2)
        self.assertEqual(manifest["val_combined_sha256_before"], manifest["val_combined_sha256_after"])
        self.assert_val_untouched()
        for record in manifest["records"]:
            self.assertEqual(sha(destination / record["output"]), record["output_sha256"])

    def test_same_seed_is_reproducible_and_different_seed_changes_outputs(self) -> None:
        first = self.out("seed_a")
        second = self.out("seed_b")
        other_seed = self.out("seed_c", "course1000_r5_e07_augment_v1_s123")
        result_first = augment.apply_r5_photosem_augmentation(
            self.manifest, first, training_seed=42, dry_run=False
        )
        result_second = augment.apply_r5_photosem_augmentation(
            self.manifest, second, training_seed=42, dry_run=False
        )
        self.assertEqual(result_first["records"], result_second["records"])
        for record in result_first["records"]:
            self.assertEqual(
                (first / record["output"]).read_bytes(),
                (second / record["output"]).read_bytes(),
            )
        result_other = augment.apply_r5_photosem_augmentation(
            self.manifest, other_seed, training_seed=123, dry_run=False
        )
        self.assertEqual(result_other["rng_seed"], 123)
        self.assertNotEqual(
            {record["output_sha256"] for record in result_first["records"]},
            {record["output_sha256"] for record in result_other["records"]},
        )
        self.assert_val_untouched()

    def test_existing_directory_and_invalid_experiment_names_are_refused(self) -> None:
        destination = self.out("existing")
        augment.apply_r5_photosem_augmentation(self.manifest, destination, training_seed=42, dry_run=False)
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run), self.assertRaises(FileExistsError):
                augment.apply_r5_photosem_augmentation(
                    self.manifest, destination, training_seed=42, dry_run=dry_run
                )
        for bad_name in ("not_explicit_out", "course1000_r5_e01_baseline_s42", "course1000_r5_e08_crop_s42"):
            with self.subTest(bad_name=bad_name), self.assertRaises(ValueError):
                augment.apply_r5_photosem_augmentation(
                    self.manifest, self.root / "bad" / bad_name, training_seed=42
                )
        destination2 = self.out("name_mismatch", "course1000_r5_e07_augment_v1_s123")
        with self.assertRaisesRegex(ValueError, "basename"):
            augment.apply_r5_photosem_augmentation(
                self.manifest,
                destination2,
                training_seed=42,
                experiment_name="course1000_r5_e07_augment_v1_s42",
            )

    def test_train_only_and_manifest_boundary_checks(self) -> None:
        # Test/holdout manifest row is refused and no output is created.
        test_rows = [*self.rows, {**self.rows[0], "split": "test", "label": "wearing", "crop": self.rows[0]["crop"]}]
        bad_test_manifest = self.source_root / "bad_test_manifest.json"
        bad_test_manifest.write_text(json.dumps(test_rows), encoding="utf-8")
        destination = self.out("bad_test", "course1000_r5_e07_augment_v1_s123")
        with self.assertRaisesRegex(ValueError, "train/val rows only"):
            augment.apply_r5_photosem_augmentation(
                bad_test_manifest, destination, training_seed=42, dry_run=False
            )
        self.assertFalse(destination.exists())

        # Manifest with only val rows has nothing to augment.
        val_only = self.source_root / "val_only_manifest.json"
        val_only.write_text(json.dumps([row for row in self.rows if row["split"] == "val"]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "No train split crops"):
            augment.apply_r5_photosem_augmentation(
                val_only, self.out("val_only", "course1000_r5_e07_augment_v1_s124"), training_seed=42
            )

        # Path escape / missing crop files are refused.
        escape_rows = [{**self.rows[0], "crop": "../outside.png"}]
        escape_manifest = self.source_root / "escape.json"
        escape_manifest.write_text(json.dumps(escape_rows), encoding="utf-8")
        with self.assertRaises(ValueError):
            augment.apply_r5_photosem_augmentation(
                escape_manifest, self.out("escape", "course1000_r5_e07_augment_v1_s125"), training_seed=42
            )
        missing_rows = [{**self.rows[0], "crop": "crops/train/wearing/missing.png"}]
        missing_manifest = self.source_root / "missing.json"
        missing_manifest.write_text(json.dumps(missing_rows), encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            augment.apply_r5_photosem_augmentation(
                missing_manifest, self.out("missing", "course1000_r5_e07_augment_v1_s126"), training_seed=42
            )

        # A train-only manifest is accepted and does not touch val source files.
        train_rows = [row for row in self.rows if row["split"] == "train"]
        train_manifest = self.source_root / "train_only.json"
        train_manifest.write_text(json.dumps(train_rows), encoding="utf-8")
        destination_train = self.out("train_only", "course1000_r5_e07_augment_v1_s127")
        result = augment.apply_r5_photosem_augmentation(
            train_manifest, destination_train, training_seed=42, dry_run=False
        )
        self.assertEqual(result["created"], 2)
        self.assertEqual(result["val_files_checked"], 0)
        self.assertEqual(len(result["records"]), 2)
        self.assertTrue(all(record["split"] == "train" for record in result["records"]))
        self.assert_val_untouched()

    def test_cli_defaults_to_dry_run(self) -> None:
        destination = self.out("cli")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            augment.main([
                "--manifest", str(self.manifest),
                "--output-root", str(destination),
                "--training-seed", "42",
            ])
        output = json.loads(buffer.getvalue())
        self.assertTrue(output["dry_run"])
        self.assertEqual(output["planned_copies"], 2)
        self.assertEqual(output["created_copies"], 0)
        self.assertFalse(destination.exists())
        self.assert_val_untouched()


if __name__ == "__main__":
    unittest.main()
