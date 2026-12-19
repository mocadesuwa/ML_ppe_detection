"""Synthetic tests for Adapt-B DS-REF-01 training/conversion I/O adaptation."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from PIL import Image

from scripts import convert_course1000 as converter
from scripts import course1000_experiments as experiments
from scripts import ds_training_io as ds_io
from scripts import r5_augment, r5_candidate_convert, r5_preregistration as prereg
from scripts import local_config
from scripts.goggles_training import prepare
from src.common import load_yaml, project_path, sha256, write_json


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_png(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="PNG")


def _add_prelabel_face_box_columns(root: Path) -> None:
    """Add synthetic prelabel face_box metadata columns to the tiny manifest."""
    manifest = root / "dataset/goggles/manifest.csv"
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    for column in ("face_box_present", "face_box_status", "face_box_origin"):
        if column not in fieldnames:
            fieldnames.append(column)
    for row in rows:
        if row["split"] == "val":
            row["face_box_present"] = "true"
            row["face_box_status"] = "prelabel"
            row["face_box_origin"] = "yolov8n-face.onnx_prelabel"
        else:
            row.setdefault("face_box_present", "false")
            row.setdefault("face_box_status", "")
            row.setdefault("face_box_origin", "")
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_new_dataset(root: Path) -> dict[str, object]:
    """Create a tiny complete DS-REF-01 dataset tree (not the real dataset)."""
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
                "sha256": _sha(image_path),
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
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: face\n",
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
    return {"rows": rows, "manifest": manifest}


@contextmanager
def _tiny_course1000_counts():
    with mock.patch.multiple(
        experiments,
        EXPECTED_TOTAL=6,
        EXPECTED_LABELS={"wearing": 3, "not_wearing": 3},
        EXPECTED_SPLITS={"train": 2, "val": 2, "test": 2},
        EXPECTED_SPLIT_LABELS={
            "train:wearing": 1,
            "train:not_wearing": 1,
            "val:wearing": 1,
            "val:not_wearing": 1,
            "test:wearing": 1,
            "test:not_wearing": 1,
        },
        EXPECTED_GROUPS=6,
    ):
        yield


def _e07_config_dict() -> dict[str, object]:
    return {
        "name": "course1000_r5_e07_augment_v1_s42",
        "stage": "E07",
        "experiment_id": "E07",
        "data": "dataset/goggles",
        "holdout": "dataset/goggles/test",
        "source_frozen": "dataset/originals",
        "face_weights": "weights/yolov8n-face.onnx",
        "initial_weights": "results/ppe-yolo-two-stage-20261208/yolo11n-cls.pt",
        "smoke_epochs": 2,
        "epochs": 2,
        "batch": 2,
        "seed": 42,
        "device": "0",
        "dataloader_workers": 0,
        "cache": False,
        "crop_geometry": "production",
        "augment": r5_augment.R5_PHOTOSEM_DEFAULTS,
        "hard_negative": {"mode": "none"},
    }


def _make_e01_crops(root: Path) -> Path:
    crop_root = root / experiments.CROPS / "course1000_e01_baseline"
    rows: list[dict[str, object]] = []
    counts = {"train": {"wearing": 0, "not_wearing": 0}, "val": {"wearing": 0, "not_wearing": 0}}
    for index, (split, label) in enumerate((
        ("train", "wearing"), ("train", "not_wearing"),
        ("val", "wearing"), ("val", "not_wearing"),
    )):
        name = f"source_{index}.png"
        relative = f"crops/{split}/{label}/{Path(name).stem}.png"
        _write_png(crop_root / relative, (index * 50, 20, 30))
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


class NewLayoutLoaderAndGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.fixture = _build_new_dataset(self.root)

    def test_new_layout_identity_contract_and_no_legacy_fallback(self) -> None:
        identity = ds_io.load_course1000_identity(self.root)
        self.assertEqual(identity["data_version"], "course1000_v1_20261219")
        self.assertEqual(identity["counts"]["total"], 6)
        self.assertEqual(identity["groups_count"], 6)
        self.assertEqual(identity["cross_split_groups"], {})
        self.assertEqual(len(identity["rows_by_split"]["val"]), 2)
        self.assertEqual(identity["rows_by_split"]["val"][0]["path"].split("/")[0], "dataset")
        self.assertTrue(identity["goggles_manifest_sha256"])
        self.assertTrue(identity["structure_sha256"])

        (self.root / "dataset/faces/data.yaml").unlink()
        with self.assertRaises(Exception):
            ds_io.load_course1000_identity(self.root)

    def test_new_layout_hash_mismatch_is_rejected(self) -> None:
        image = self.root / "dataset/goggles/train/wearing/train_wearing.png"
        image.write_bytes(b"changed-bytes")
        with self.assertRaises(ValueError):
            ds_io.load_course1000_identity(self.root)

    def test_reference_heads_stay_unavailable_and_prelabels_are_not_promoted(self) -> None:
        _add_prelabel_face_box_columns(self.root)
        # Face labels are a separate face-detector view, not manual head boxes.
        faces_label = self.root / "dataset/faces/labels/val/val_wearing.txt"
        faces_label.parent.mkdir(parents=True, exist_ok=True)
        faces_label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        identity = ds_io.load_course1000_identity(self.root, verify_image_hashes=False)
        self.assertEqual(identity["reference_heads"], {
            "available": 0,
            "total": 6,
            "by_split": {"train": 0, "val": 0, "test": 0},
            "source": None,
            "note": identity["reference_heads"]["note"],
        })
        for split in ("train", "val", "test"):
            for row in identity["rows_by_split"][split]:
                self.assertIsNone(row["reference_head"])
                self.assertIsNone(row["box_xyxy"])
        val_row = identity["rows_by_split"]["val"][0]
        self.assertTrue(val_row["face_box_present"])
        self.assertEqual(val_row["face_box_status"], "prelabel")
        self.assertEqual(val_row["face_box_origin"], "yolov8n-face.onnx_prelabel")

    def test_val_new_layout_keeps_localization_uncounted_without_manual_heads(self) -> None:
        import contextlib
        import io
        from scripts import val
        from src.inference.yolo_labels import NOT_WEARING, WEARING

        _add_prelabel_face_box_columns(self.root)
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            _tiny_course1000_counts(),
            mock.patch("sys.argv", ["val", "--no-resize-oversize"]),
            mock.patch.object(val, "load_local", return_value={}),
            mock.patch.object(val, "load_yaml", return_value={
                "data": str(self.root / "dataset/goggles"), "face_weights": "face",
            }),
            mock.patch.object(val, "inference_pipeline") as factory,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            pipeline = factory.return_value
            pipeline.classifier_digest = "fixture"
            pipeline.classifier_weights = self.root / "best.pt"
            pipeline.predict.side_effect = [
                {"label": WEARING, "face_box": (1, 2, 3, 4), "reason": "yolo_classified"},
                {"label": NOT_WEARING, "face_box": (1, 2, 3, 4), "reason": "yolo_classified"},
            ]
            val.main()
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["localization"], {"total": 0, "correct": 0})
        denominator = report["localization_denominator"]
        self.assertEqual(denominator["total_rows"], 2)
        self.assertEqual(denominator["effective_with_manual_head"], 0)
        self.assertEqual(denominator["uncounted_missing_manual_head"], 2)
        self.assertEqual(denominator["uncounted_unknown_label"], 0)
        self.assertEqual(denominator["uncounted_total"], 2)
        self.assertEqual(
            report["classification_after_reverse_on_localized"],
            {"total": 2, "correct": 2},
        )
        summary = stderr.getvalue()
        self.assertIn("人脸定位：无人工头框标注，不统计", summary)
        self.assertIn("定位分母：有效 0/2 | 未统计分母 2/2", summary)

    def test_write_guard_rejects_all_dataset_trees_and_old_paths(self) -> None:
        bad_paths = (
            self.root / "dataset/processed/out",
            self.root / "dataset/interim/codebuddy1/out",
            self.root / "dataset/interim/eye_crops/course1000_r5_e07_augment_v1_s42",
            self.root / "dataset/goggles/train/wearing/out",
            self.root / "weights/out",
            self.root / ".archive/out",
        )
        for path in bad_paths:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "protected"):
                ds_io.assert_writable_output(path, base=self.root, label="test output")
            self.assertFalse(path.exists())
        allowed = self.root / ".cache/dataset_work/temporary/out"
        self.assertEqual(ds_io.assert_writable_output(allowed, base=self.root), allowed.resolve())
        results = self.root / "results/exp"
        self.assertEqual(ds_io.assert_writable_output(results, base=self.root), results.resolve())

    def test_repo_local_outputs_limited_to_results_and_dataset_work(self) -> None:
        repo = project_path(".")
        with self.assertRaisesRegex(ValueError, "results/ or .cache/dataset_work"):
            ds_io.assert_writable_output(repo / "tmp_out", base=repo)
        with self.assertRaisesRegex(ValueError, "dataset_work"):
            ds_io.assert_writable_output(repo / ".cache/other_out", base=repo)
        self.assertEqual(
            ds_io.assert_writable_output(repo / "results/synthetic_check", base=repo),
            (repo / "results/synthetic_check").resolve(),
        )


class ExperimentPathAdaptationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        _build_new_dataset(self.root)
        _make_e01_crops(self.root)
        self.face = self.root / experiments.FACE_WEIGHTS
        self.face.parent.mkdir(parents=True, exist_ok=True)
        self.face.write_bytes(b"face-dummy")
        self.initial = self.root / experiments.INITIAL_WEIGHTS
        self.initial.parent.mkdir(parents=True, exist_ok=True)
        self.initial.write_bytes(b"initial-dummy")
        self.config = self.root / "e07.yaml"
        import yaml

        self.config.write_text(yaml.safe_dump(_e07_config_dict()), encoding="utf-8")
        self.weights = self.root / "candidate.pt"
        self.weights.write_bytes(b"candidate")

    def test_validate_config_accepts_new_paths_and_rejects_legacy(self) -> None:
        raw = load_yaml(self.config)
        with _tiny_course1000_counts():
            plan = experiments.validate_experiment_config(raw, root=self.root)
        self.assertEqual(plan["data"], "dataset/goggles")
        self.assertEqual(plan["holdout"], "dataset/goggles/test")
        self.assertEqual(plan["source_frozen"], "dataset/originals")
        for change in (
            {"data": "dataset/processed/course1000_v1_20261219_yolo"},
            {"data": "dataset/interim/eye_crops"},
            {"holdout": "dataset/processed/course1000_v1_20261219_yolo/holdout"},
            {"source_frozen": "dataset/processed/course1000_v1_20261219"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiments.validate_experiment_config({**raw, **change}, root=self.root)

    def test_e07_preflight_uses_cache_crops_and_never_rebuilds_old_tree(self) -> None:
        with _tiny_course1000_counts(), mock.patch.object(experiments, "FACE_SHA", sha256(self.face)):
            plan = experiments.preflight_plan(self.config, root=self.root)
        self.assertEqual(Path(plan["results"]), self.root / "results" / "course1000_r5_e07_augment_v1_s42")
        self.assertEqual(
            Path(plan["eye_crops"]),
            self.root / ".cache/dataset_work/temporary/course1000_eye_crops/course1000_r5_e07_augment_v1_s42",
        )
        self.assertIn("goggles_manifest", plan["sha256"])
        self.assertIn("structure", plan["sha256"])
        self.assertIn("ds_training_io_module", experiments.module_sha256_map())
        self.assertFalse((self.root / "dataset/interim").exists())
        self.assertFalse((self.root / "dataset/processed").exists())
        self.assertFalse(Path(plan["results"]).exists())
        self.assertFalse(Path(plan["eye_crops"]).exists())

    def test_evaluation_reads_new_manifest_and_blocks_old_output(self) -> None:
        def fake_predict(pipeline, content, *, resize_oversize=False):
            del pipeline, content, resize_oversize
            return ({
                "label": "wearing_goggles",
                "reason": "yolo_classified",
                "probabilities": {"wearing": 0.9, "not_wearing": 0.1},
                "elapsed_ms": 1.0,
                "device": "cpu",
                "face_box": [1, 2, 3, 4],
                "weights_sha256": "0" * 64,
                "face_weights_sha256": "0" * 64,
            }, False)

        out = self.root / "evals/eval_val"
        old_out = self.root / "dataset/interim/eval_val"
        with _tiny_course1000_counts(), \
                mock.patch("scripts.val.predict_validation_image", side_effect=fake_predict), \
                mock.patch("src.inference.goggles_yolo.create_inference_pipeline", return_value=object()):
            result = experiments.run_evaluation(
                self.weights, split="val", out_dir=out, root=self.root, device="cpu",
            )
            self.assertEqual(result["metrics"]["total"], 2)
            self.assertEqual(result["meta"]["data_version"], "course1000_v1_20261219")
            self.assertIn("data_manifest_sha256", result["meta"])
            self.assertNotIn("frozen_manifest", result["meta"])
            self.assertTrue((out / "metrics.json").is_file())
            with self.assertRaisesRegex(ValueError, "protected"):
                experiments.run_evaluation(
                    self.weights, split="val", out_dir=old_out, root=self.root, device="cpu",
                )
            self.assertFalse(old_out.exists())


class SupportScriptGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        _build_new_dataset(self.root)

    def test_r5_augment_and_candidate_output_guards(self) -> None:
        base_crops = self.root / ".cache/dataset_work/temporary/e01"
        rows = []
        counts = {"train": {"wearing": 0, "not_wearing": 0}, "val": {"wearing": 0, "not_wearing": 0}}
        for index, (split, label) in enumerate((
            ("train", "wearing"), ("train", "not_wearing"),
            ("val", "wearing"), ("val", "not_wearing"),
        )):
            relative = f"crops/{split}/{label}/{index}.png"
            _write_png(base_crops / relative, (index * 20, 10, 20))
            counts[split][label] += 1
            rows.append({"split": split, "label": label, "source": f"{index}.png", "source_sha": "0" * 64,
                         "group": index + 1, "crop": relative})
        write_json(base_crops / "crop_manifest.json", rows)
        name = "course1000_r5_e07_augment_v1_s42"
        bad = self.root / "dataset/interim" / name
        with self.assertRaisesRegex(ValueError, "protected"):
            r5_augment.apply_r5_photosem_augmentation(
                base_crops / "crop_manifest.json", bad, training_seed=42, experiment_name=name,
                dry_run=True, base=self.root,
            )
        self.assertFalse(bad.exists())
        good = self.root / ".cache/dataset_work/temporary" / name
        result = r5_augment.apply_r5_photosem_augmentation(
            base_crops / "crop_manifest.json", good, training_seed=42, experiment_name=name,
            dry_run=True, base=self.root,
        )
        self.assertTrue(result["dry_run"])
        self.assertFalse(good.exists())

        with self.assertRaisesRegex(ValueError, "protected"):
            r5_candidate_convert._guard_output_dir(
                self.root / "dataset/interim/x", self.root / "candidates", self.root
            )
        allowed = r5_candidate_convert._guard_output_dir(
            self.root / ".cache/dataset_work/temporary/x", self.root / "candidates", self.root
        )
        self.assertEqual(allowed, (self.root / ".cache/dataset_work/temporary/x").resolve())

    def test_prereg_and_ledger_refuse_old_dataset_outputs(self) -> None:
        config = self.root / "config.yaml"
        config.write_text("name: course1000_r5_e07_augment_v1_s42\n", encoding="utf-8")
        manifest = self.root / "dataset/goggles/manifest.csv"
        initial = self.root / "initial.pt"
        initial.write_bytes(b"initial")
        record = prereg.build_preregistration(
            experiment_name="course1000_r5_e07_augment_v1_s42",
            seed=42,
            config_path=config,
            data_version="course1000_v1_20261219",
            data_manifest_path=manifest,
            selected_criteria=[{"metric": "end_to_end_correct", "operator": ">=", "value": 1}],
            initial_weights_path=initial,
            base=self.root,
        )
        bad = self.root / "dataset/interim/round5/prereg.json"
        with self.assertRaisesRegex(ValueError, "protected"):
            prereg.write_preregistration(bad, record, base=self.root)
        self.assertFalse(bad.exists())
        good = self.root / "results/prereg.json"
        self.assertEqual(prereg.write_preregistration(good, record, base=self.root), good.resolve())
        bad_ledger = self.root / "dataset/interim/ledger.jsonl"
        entry = {
            "schema_version": prereg.LEDGER_SCHEMA_VERSION,
            "event": "test_evaluation_claimed",
            "experiment_name": record["experiment_name"],
            "eval_dir": "eval_test",
            "preregistration_sha256": sha256(good),
            "recorded_at_beijing": "2026-12-19T12:00:00+08:00",
        }
        with self.assertRaisesRegex(ValueError, "protected"):
            prereg.append_ledger_record(bad_ledger, entry, base=self.root)
        self.assertFalse(bad_ledger.exists())

    def test_prepare_and_convert_guards_and_new_source_loader(self) -> None:
        bad_crops = self.root / "dataset/goggles/eye_crops/exp"
        class Detector:
            def boxes(self, frame):
                return []
        with self.assertRaisesRegex(ValueError, "protected"):
            prepare(
                Detector(), source_dir=self.root / "dataset/goggles",
                holdout_dir=self.root / "dataset/goggles/test", crop_root=bad_crops,
            )
        loaded = converter._load_source_records(self.root / "dataset/goggles")
        self.assertEqual(loaded["mode"], "new")
        self.assertEqual(len(loaded["rows"]), 6)
        with self.assertRaisesRegex(ValueError, "protected"):
            converter.convert(
                self.root / "dataset/goggles", self.root / "dataset/processed/out",
            )

    def test_local_config_precedence_and_legacy_path_rejection(self) -> None:
        local = {"data": {"train": "dataset/goggles"}, "train": {"epochs": 5}, "experiment": "exp_local"}
        plan = local_config.training_plan(
            {"data": "dataset/goggles", "epochs": 20, "seed": 1}, local, {"epochs": 3}
        )
        self.assertEqual(plan["data"], "dataset/goggles")
        self.assertEqual(plan["epochs"], 3)
        self.assertEqual(plan["name"], "exp_local")
        self.assertEqual(plan["seed"], 1)
        local_config.validate_active_dataset_paths(local)
        for bad in (
            {"data": {"train": "dataset/processed/course300_20261216_yolo"}},
            {"data": {"holdout": "dataset/interim/codebuddy1/round4/M4_train"}},
            {"face_train": {"data": "dataset/processed/face_detect_v1/data.yaml"}},
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "retired"):
                local_config.validate_active_dataset_paths(bad)


if __name__ == "__main__":
    unittest.main()
