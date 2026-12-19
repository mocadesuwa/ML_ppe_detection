"""Synthetic tests for the course1000 audit/conversion view."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts import convert_course1000 as converter
from src.common import dataset_config, require_review, sha256


class ConvertCourse1000Tests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.rows: list[dict[str, object]] = []
        index = 0
        # Include basename collisions and a TIFF training image to exercise the converter safeguards.
        fixtures = [
            ("train", "wearing", "group_a", "a.png", "png"),
            ("train", "wearing", "group_a", "dupe.png", "tif"),
            ("train", "not_wearing", "group_b", "a.png", "png"),
            ("train", "not_wearing", "group_b", "b.png", "jpg"),
            ("val", "wearing", "group_c", "v.png", "png"),
            ("val", "not_wearing", "group_c", "vn.png", "png"),
            ("test", "wearing", "group_d", "t.png", "png"),
            ("test", "not_wearing", "group_d", "tn.png", "png"),
        ]
        for split, label, group, name, kind in fixtures:
            index += 1
            directory = self.source / split / label / group
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (f"{index:02d}_" + name)
            image = Image.new("RGB", (32, 24), (index * 20 % 255, 10, 20))
            if kind == "jpg":
                path = path.with_suffix(".jpg")
                image.save(path, format="JPEG")
            elif kind == "tif":
                path = path.with_suffix(".tif")
                image.save(path, format="TIFF")
            else:
                image.save(path, format="PNG")
            self.rows.append({
                "uid": f"uid_{index}",
                "key": f"key_{index}",
                "split": split,
                "label": label,
                "group": group,
                "path": path.as_posix(),
                "sha256": sha256(path),
                "review_note": f"review note {index}",
                "label_status": "verified",
                "license": "Public domain",
            })
        (self.source / "manifest.json").write_text(
            json.dumps({"schema_version": "course1000_v1", "records": self.rows}), encoding="utf-8"
        )
        (self.source / "freeze_record.json").write_text("{}", encoding="utf-8")
        self.output = self.root / "output"
        self.evidence = self.root / "evidence"
        self.audit = {
            "ok": True,
            "passed": 1,
            "failed": 0,
            "manifest_sha256": sha256(self.source / "manifest.json"),
            "freeze_record_sha256": sha256(self.source / "freeze_record.json"),
        }

    def test_conversion_preserves_provenance_unique_names_and_source(self) -> None:
        before = {path: sha256(path) for path in self.source.rglob("*") if path.is_file()}
        counts_patch = {"train": 4, "val": 2, "test": 2}
        with (
            patch.object(converter, "audit_source", return_value=self.audit),
            patch.object(converter, "EXPECTED_SPLIT", counts_patch),
        ):
            counts = converter.convert(self.source, self.output, evidence_dir=self.evidence)
        self.assertEqual(counts, counts_patch)
        after = {path: sha256(path) for path in self.source.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        config = dataset_config(self.output / "data.yaml")
        require_review(config)
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        filenames = [row["filename"] for rows in manifest["splits"].values() for row in rows]
        self.assertEqual(len(filenames), 8)
        self.assertEqual(len(set(filenames)), 8)
        self.assertEqual(manifest["source_manifest_sha256"], self.audit["manifest_sha256"])
        converted = [row for rows in manifest["splits"].values() for row in rows if row["converted_from_tif"]]
        self.assertEqual(len(converted), 1)
        self.assertTrue(converted[0]["filename"].endswith(".png"))
        self.assertTrue(converted[0]["source_path"].endswith(".tif"))
        self.assertEqual(converted[0]["source_record"]["uid"], "uid_2")
        self.assertEqual(converted[0]["review_note"], "review note 2")
        self.assertEqual(converted[0]["license"], "Public domain")
        self.assertTrue((self.output / "holdout" / "manifest.json").is_file())
        holdout = json.loads((self.output / "holdout" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(holdout["rows"]), 2)
        self.assertTrue((self.evidence / "manifest_audit.json").is_file())
        self.assertTrue((self.evidence / "manifest_sha256.txt").is_file())
        with self.assertRaises(FileExistsError):
            with (
                patch.object(converter, "audit_source", return_value=self.audit),
                patch.object(converter, "EXPECTED_SPLIT", counts_patch),
            ):
                converter.convert(self.source, self.output, evidence_dir=self.evidence)

    def test_real_audit_rejects_unfrozen_small_manifest(self) -> None:
        with self.assertRaisesRegex(ValueError, "Frozen course1000 audit failed"):
            converter.audit_source(self.source)


if __name__ == "__main__":
    unittest.main()
