"""Synthetic tests for course300 conversion and head-box-optional preparation."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import convert_course300 as converter
from scripts import ds_training_io as ds_io
from scripts.convert_course300 import convert
from src.common import dataset_config, project_path, require_review, sha256


class ConvertCourse300Tests(unittest.TestCase):
    def setUp(self) -> None:
        from PIL import Image

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        rows = []
        groups = {"train": ("train_group",), "val": ("val_group",), "test": ("test_group",)}
        labels = {"train": ("wearing", "not_wearing"), "val": ("wearing", "not_wearing"), "test": ("not_wearing", "wearing")}
        index = 0
        for split in ("train", "val", "test"):
            for label in labels[split]:
                for repeat in range(2 if split == "train" else 1):
                    index += 1
                    name = f"{index:04d}.png"
                    path = self.source / split / label / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (32, 24), (index, 0, 0)).save(path)
                    rows.append({
                        "id": index,
                        "split": split,
                        "label": label,
                        "group": groups[split][0],
                        "file": f"{split}/{label}/{name}",
                        "sha256": sha256(path),
                    })
        (self.source / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
        self.output = self.root / "output"
        self.holdout = self.root / "holdout"
        self.v5 = self.root / "v5.json"
        box = [4, 4, 20, 18]
        self.v5.write_text(json.dumps({
            "splits": {"train": [{
                "filename": rows[0]["file"].rsplit("/", 1)[-1],
                "sha256": rows[0]["sha256"],
                "class_ids": [0],
                "box_xyxy": box,
            }]}
        }), encoding="utf-8")
        self.box = box

    def test_converts_without_mutating_source_and_writes_reviewed_dataset(self) -> None:
        counts = convert(self.source, self.output, self.holdout, v5_manifest=self.v5)
        self.assertEqual(counts, {"train": 4, "val": 2, "test": 2})
        config = dataset_config(self.output / "data.yaml")
        require_review(config)
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        train_rows = manifest["splits"]["train"]
        self.assertEqual(train_rows[0]["box_xyxy"], self.box)
        self.assertIsNone(train_rows[2]["box_xyxy"])
        self.assertEqual(train_rows[0]["class_ids"], [0])
        self.assertEqual(manifest["splits"]["val"][0]["class_ids"], [0])
        self.assertTrue(all(row["box_xyxy"] is None for split in ("val", "test") for row in manifest["splits"][split]))
        head_label = (self.output / "labels" / "train" / (Path(train_rows[0]["filename"]).stem + ".txt")).read_text(encoding="utf-8")
        marker_label = (self.output / "labels" / "train" / (Path(train_rows[2]["filename"]).stem + ".txt")).read_text(encoding="utf-8")
        self.assertNotEqual(head_label, marker_label)
        self.assertTrue(marker_label.endswith("0.50000000 0.50000000 1.00000000 1.00000000\n"))
        holdout = json.loads((self.holdout / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(holdout["rows"]), 2)
        with self.assertRaises(FileExistsError):
            convert(self.source, self.output, self.holdout)

    def test_defaults_are_safe_and_cli_requires_explicit_historical_source(self) -> None:
        self.assertIsNone(converter.SOURCE)
        self.assertIsNone(converter.V5_MANIFEST)
        self.assertEqual(converter.OUTPUT, ".cache/dataset_work/temporary/course300_20261216_yolo")
        self.assertEqual(converter.HOLDOUT, ".cache/dataset_work/temporary/course300_20261216_holdout")
        self.assertEqual(
            ds_io.assert_writable_output(project_path(converter.OUTPUT)),
            project_path(converter.OUTPUT),
        )
        self.assertEqual(
            ds_io.assert_writable_output(project_path(converter.HOLDOUT)),
            project_path(converter.HOLDOUT),
        )
        legacy_processed = project_path("dataset/processed")
        existed = legacy_processed.exists()
        stderr = io.StringIO()
        with (
            patch("sys.argv", ["convert_course300"]),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            converter.main()
        self.assertEqual(raised.exception.code, 2)
        message = stderr.getvalue()
        self.assertIn("历史复现", message)
        self.assertIn("--source", message)
        self.assertIn("dataset/processed", message)
        if not existed:
            self.assertFalse(legacy_processed.exists())

    def test_help_describes_historical_reproduction_and_safe_defaults(self) -> None:
        stdout = io.StringIO()
        with (
            patch("sys.argv", ["convert_course300", "--help"]),
            contextlib.redirect_stdout(stdout),
            self.assertRaises(SystemExit) as raised,
        ):
            converter.main()
        self.assertEqual(raised.exception.code, 0)
        text = stdout.getvalue()
        for expected in (
            "历史复现",
            "dataset/processed/course300_20261216",
            "--source",
            ".cache/dataset_work/temporary/",
            "拒绝",
        ):
            self.assertIn(expected, text)

    def test_cli_explicit_historical_paths_preserve_legacy_conversion_semantics(self) -> None:
        output = self.root / "cli_output"
        holdout = self.root / "cli_holdout"
        legacy_processed = project_path("dataset/processed")
        existed = legacy_processed.exists()
        stdout = io.StringIO()
        with (
            patch("sys.argv", [
                "convert_course300",
                "--source", str(self.source),
                "--output", str(output),
                "--holdout", str(holdout),
                "--v5-manifest", str(self.v5),
            ]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            converter.main()
        self.assertIn("训练 4 张", stdout.getvalue())
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["source"], converter.HISTORICAL_SOURCE)
        self.assertEqual(manifest["splits"]["train"][0]["box_xyxy"], self.box)
        self.assertIsNone(manifest["splits"]["train"][2]["box_xyxy"])
        holdout_rows = json.loads((holdout / "manifest.json").read_text(encoding="utf-8"))["rows"]
        self.assertEqual(len(holdout_rows), 2)
        self.assertEqual(holdout_rows[0]["class_ids"], manifest["splits"]["test"][0]["class_ids"])
        if not existed:
            self.assertFalse(legacy_processed.exists())

    def test_convert_rejects_protected_dataset_outputs_without_creating_legacy_tree(self) -> None:
        legacy_processed = project_path("dataset/processed")
        existed = legacy_processed.exists()
        old_output = legacy_processed / "course300_20261216_yolo"
        old_holdout = legacy_processed / "course300_20261216_holdout"
        with self.assertRaisesRegex(ValueError, "protected"):
            convert(self.source, old_output, old_holdout, v5_manifest=self.v5)
        safe_output = self.root / "safe_output"
        with self.assertRaisesRegex(ValueError, "protected"):
            convert(self.source, safe_output, old_holdout, v5_manifest=self.v5)
        self.assertFalse(safe_output.exists())
        if not existed:
            self.assertFalse(legacy_processed.exists())
        with (
            patch("sys.argv", [
                "convert_course300",
                "--source", str(self.source),
                "--output", "dataset/processed/course300_20261216_yolo",
                "--holdout", str(self.root / "cli_rejected_holdout"),
            ]),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(ValueError, "protected"),
        ):
            converter.main()
        self.assertFalse((self.root / "cli_rejected_holdout").exists())
        if not existed:
            self.assertFalse(legacy_processed.exists())

    def test_missing_historical_source_error_explains_legacy_reproduction(self) -> None:
        with self.assertRaises(FileNotFoundError) as raised:
            convert(self.root / "missing_source", self.output, self.holdout)
        message = str(raised.exception)
        self.assertIn("Historical course300 source manifest.json", message)
        self.assertIn("dataset/processed/course300_20261216", message)
        self.assertIn("explicit historical/backup source", message)

    def test_prepare_includes_rows_without_head_boxes_and_requires_single_face(self) -> None:
        from PIL import Image

        from scripts.goggles_training import prepare

        source = self.root / "crop_source"
        holdout_dir = self.root / "crop_holdout"
        splits = {"train": [], "val": []}
        index = 0
        for split, per_class in (("train", 10), ("val", 3)):
            for class_id, label in enumerate(("wearing", "not_wearing")):
                for repeat in range(per_class):
                    index += 1
                    name = f"{index:04d}.png"
                    image_dir = source / "images" / split
                    image_dir.mkdir(parents=True, exist_ok=True)
                    path = image_dir / name
                    Image.new("RGB", (64, 64), (index, class_id, 0)).save(path)
                    splits[split].append({
                        "filename": name,
                        "group": index,
                        "class_ids": [class_id],
                        "sha256": sha256(path),
                        "box_xyxy": None,
                    })
        source.mkdir(exist_ok=True)
        (source / "manifest.json").write_text(json.dumps({"splits": splits}), encoding="utf-8")
        holdout_dir.mkdir()
        (holdout_dir / "manifest.json").write_text(json.dumps({"rows": []}), encoding="utf-8")

        class Detector:
            def boxes(self, frame):
                return [((10, 10, 50, 50), 0.95)]

        crops = self.root / "crops"
        data = prepare(Detector(), source_dir=source, holdout_dir=holdout_dir, crop_root=crops)
        rows = json.loads((crops / "crop_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 26)
        self.assertTrue(all(row["matched_faces"] == 1 and row["crop"] for row in rows))
        self.assertTrue((data / "train" / "wearing").is_dir())


class ValidationWithoutHeadBoxesTests(unittest.TestCase):
    def test_summary_reports_no_head_boxes_and_uses_detected_face(self) -> None:
        import contextlib
        import io
        import hashlib
        from unittest.mock import patch

        from scripts import val
        from src.inference.yolo_labels import NOT_WEARING, WEARING

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        images = root / "images" / "val"
        images.mkdir(parents=True)
        rows = []
        for index, category in enumerate((0, 1)):
            path = images / f"{index}.jpg"
            path.write_bytes(f"fixture-{index}".encode())
            rows.append({
                "filename": path.name,
                "class_ids": [category],
                "box_xyxy": None,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        (root / "manifest.json").write_text(json.dumps({"splits": {"val": rows}}), encoding="utf-8")
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", ["val", "--no-resize-oversize"]),
            patch.object(val, "load_local", return_value={}),
            patch.object(val, "load_yaml", return_value={"data": str(root), "face_weights": "face"}),
            patch.object(val, "dataset_config", return_value={}),
            patch.object(val, "require_review"),
            patch.object(val, "inference_pipeline") as factory,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            pipeline = factory.return_value
            pipeline.classifier_digest = "fixture"
            pipeline.classifier_weights = root / "best.pt"
            pipeline.predict.side_effect = [
                {"label": WEARING, "face_box": (10, 10, 40, 40), "reason": "yolo_classified"},
                {"label": NOT_WEARING, "face_box": (10, 10, 40, 40), "reason": "yolo_classified"},
            ]
            val.main()
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["localization"], {"total": 0, "correct": 0})
        self.assertEqual(report["classification_after_reverse_on_localized"], {"total": 2, "correct": 2})
        self.assertEqual(report["counts"]["wearing"]["correct"], 1)
        summary = stderr.getvalue()
        self.assertIn("人脸定位：无人工头框标注，不统计", summary)
        self.assertIn("定位后判定：2/2（100.00%）", summary)
        self.assertIn("端到端准确率：2/2（100.00%）", summary)
        self.assertIn("端到端不要求人工头框", summary)


if __name__ == "__main__":
    unittest.main()
