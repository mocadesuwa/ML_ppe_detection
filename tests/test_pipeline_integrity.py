"""Synthetic integration tests for frozen data and review provenance."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.check_dataset import validate
from src.common import dataset_config, dataset_fingerprint, require_review, sha256, write_json
from src.data.review_dataset import main as review_main


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        import yaml
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "prepared"
        self.data_path = self.root / "dataset.yaml"
        self.data_config = {"path": "prepared", "train": "images/train", "val": "images/val", "test": "images/test", "names": ["class_a"]}
        self.data_path.write_text(yaml.safe_dump(self.data_config), encoding="utf-8")

    def prepare(self):
        from PIL import Image

        splits = {}
        lists = self.output / "splits"
        lists.mkdir(parents=True)
        for group, split in enumerate(("train", "val", "test")):
            image = self.output / "images" / split / f"{split}.png"
            label = self.output / "labels" / split / f"{split}.txt"
            image.parent.mkdir(parents=True)
            label.parent.mkdir(parents=True)
            Image.new("L", (16, 16), color=group).save(image)
            label.write_text("0 0.5 0.5 0.875 0.875\n", encoding="utf-8")
            (lists / f"{split}.txt").write_text(image.name + "\n", encoding="utf-8")
            record = {
                "filename": image.name,
                "group": group,
                "class_ids": [0],
                "sha256": sha256(image),
                "label_sha256": sha256(label),
            }
            splits[split] = [record]

        write_json(self.output / "manifest.json", {"format_version": 1, "splits": splits})
        return dataset_config(self.data_path)

    def review(self):
        with patch("sys.argv", ["review_dataset", "--data", str(self.data_path), "--reviewer", "synthetic-test", "--notes", "Synthetic fixtures only", "--license-source", "temporary test fixture"]), contextlib.redirect_stdout(io.StringIO()):
            review_main()

    def test_dataset_names_reject_invalid_or_colliding_ids(self):
        import yaml
        for names in ({0.5: "class_a"}, {False: "class_a"}, {0: "class_a", "0": "other"}, [], None, {0: ""}, ["class_a", "class_a"]):
            self.data_path.write_text(yaml.safe_dump(dict(self.data_config, names=names)), encoding="utf-8")
            with self.subTest(names=names), self.assertRaises(ValueError):
                dataset_config(self.data_path)

    def test_dataset_names_accept_integer_ids_or_digit_strings(self):
        import yaml
        for names in (["class_a"], {0: "class_a"}, {"0": "class_a"}):
            self.data_path.write_text(yaml.safe_dump(dict(self.data_config, names=names)), encoding="utf-8")
            self.assertEqual(dataset_config(self.data_path)["names"], {0: "class_a"})

    def test_malformed_manifest_reports_errors_without_crashing(self):
        config = self.prepare()
        manifest = self.output / "manifest.json"
        for content in ("{}", "[]", "null", "{broken", '{"splits": {"train": [{}]}}'):
            manifest.write_text(content, encoding="utf-8")
            with self.subTest(content=content):
                report, _ = validate(config)
                self.assertFalse(report["ok"])
                self.assertTrue(report["errors"])

    def test_manifest_duplicate_and_changed_class_records_are_rejected(self):
        config = self.prepare()
        path = self.output / "manifest.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        duplicate = copy.deepcopy(original)
        duplicate["splits"]["train"].append(duplicate["splits"]["train"][0])
        changed = copy.deepcopy(original)
        changed["splits"]["train"][0]["class_ids"] = []
        for manifest in (duplicate, changed):
            write_json(path, manifest)
            report, _ = validate(config)
            self.assertFalse(report["ok"])

    def test_invalid_manifest_record_fields_are_reported(self):
        config = self.prepare()
        path = self.output / "manifest.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for changes in ({"filename": None}, {"filename": "../sample.png"}, {"group": []}, {"group": True}, {"class_ids": None}, {"class_ids": [0.5]}, {"sha256": "broken"}, {"label_sha256": None}):
            manifest = copy.deepcopy(original)
            manifest["splits"]["train"][0].update(changes)
            write_json(path, manifest)
            with self.subTest(changes=changes):
                report, _ = validate(config)
                self.assertFalse(report["ok"])
        for version in (True, 1.5, 2):
            manifest = dict(original, format_version=version)
            write_json(path, manifest)
            report, _ = validate(config)
            self.assertFalse(report["ok"])

    def test_original_manifest_format_remains_readable(self):
        config = self.prepare()
        path = self.output / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest.pop("format_version"), 1)
        for records in manifest["splits"].values():
            for record in records:
                self.assertEqual(len(record.pop("label_sha256")), 64)
        write_json(path, manifest)
        report, _ = validate(config)
        self.assertTrue(report["ok"], report["errors"])
        self.review()
        require_review(config)

    def test_removing_manifest_or_adding_orphan_label_invalidates_review(self):
        config = self.prepare()
        self.review()
        path = self.output / "manifest.json"
        content = path.read_bytes()
        path.unlink()
        report, _ = validate(config)
        self.assertFalse(report["ok"])
        with self.assertRaises(RuntimeError):
            require_review(config)
        path.write_bytes(content)
        orphan = self.output / "labels" / "train" / "orphan.txt"
        orphan.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        report, _ = validate(config)
        self.assertFalse(report["ok"])
        with self.assertRaises(RuntimeError):
            require_review(config)

    def test_changed_label_geometry_disagrees_with_frozen_manifest(self):
        config = self.prepare()
        label = next((self.output / "labels" / "train").glob("*.txt"))
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        report, _ = validate(config)
        self.assertFalse(report["ok"])
        with self.assertRaises(ValueError):
            self.review()

    def test_changed_split_list_is_reported_and_invalidates_review(self):
        config = self.prepare()
        self.review()
        require_review(config)
        path = self.output / "splits" / "train.txt"
        path.write_text("unexpected.png\n", encoding="utf-8")
        report, _ = validate(config)
        self.assertFalse(report["ok"])
        with self.assertRaises(RuntimeError):
            require_review(config)

    def test_changed_manifest_invalidates_review(self):
        config = self.prepare()
        self.review()
        before = dataset_fingerprint(config)
        path = self.output / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["splits"]["train"][0]["group"] += 1000
        write_json(path, manifest)
        self.assertNotEqual(before, dataset_fingerprint(config))
        with self.assertRaises(RuntimeError):
            require_review(config)

    def test_bad_review_record_has_clear_error(self):
        config = self.prepare()
        path = self.output / "quality_review.json"
        for content in ("[]", "null", "{broken"):
            path.write_text(content, encoding="utf-8")
            with self.subTest(content=content), self.assertRaises(RuntimeError):
                require_review(config)

    def test_review_tracks_image_label_names_and_membership_changes(self):
        config = self.prepare()
        self.review()
        baseline = dataset_fingerprint(config)
        image = next((self.output / "images" / "train").glob("*.png"))
        label = self.output / "labels" / "train" / (image.stem + ".txt")
        for path, replacement in ((image, image.read_bytes() + b"changed"), (label, b"0 0.5 0.5 0.2 0.2\n")):
            original = path.read_bytes()
            path.write_bytes(replacement)
            self.assertNotEqual(baseline, dataset_fingerprint(config))
            with self.assertRaises(RuntimeError):
                require_review(config)
            path.write_bytes(original)
        changed = dict(config, names={0: "different"})
        with self.assertRaises(RuntimeError):
            require_review(changed)
        destination = self.output / "images" / "val" / image.name
        image.rename(destination)
        try:
            with self.assertRaises(RuntimeError):
                require_review(config)
        finally:
            destination.rename(image)
        self.assertEqual(baseline, dataset_fingerprint(config))
        require_review(config)
