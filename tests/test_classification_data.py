"""Meaningful integrity and leakage checks using disposable neutral fixtures."""
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.data.check_head_crops import inspect_crops
from src.data.classification_data import export_dataset, inspect_dataset
from src.common import write_json
from src.data.prepare_head_crops import build_plan, prepare
from src.data.split_head_crops import build_split


class ClassificationDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        source = self.root / "source"
        source.mkdir()
        items = []
        for group in range(6):
            for label in range(2):
                identifier = f"sample_{group}_{label}"
                path = source / f"{identifier}.png"
                Image.new("RGB", (64, 64), (group * 30, label * 100, group + label)).save(path)
                items.append({"id": identifier, "source": str(path), "box_xyxy": [0, 0, 64, 64],
                              "group": f"group_{group}", "label": f"class_{label}"})
        self.plan_file = self.root / "heads.json"
        write_json(self.plan_file, {"format_version": 1, "items": items})
        self.crops = self.root / "crops"
        prepare(build_plan(self.plan_file, self.crops))
        checked = inspect_crops(self.crops)
        self.split_file = self.root / "splits.json"
        write_json(self.split_file, build_split(self.crops, ["class_0", "class_1"], [.5, .25, .25], 42))
        self.review_file = self.root / "review.json"
        write_json(self.review_file, {"format_version": 1, "reviewer": "synthetic test fixture",
                                     "visual_review_completed": True, "grouping_review_completed": True,
                                     "crop_fingerprint": checked["crop_fingerprint"],
                                     "accepted_ids": [item["id"] for item in checked["crops"]]})
        self.output = self.root / "classification"

    def export(self, **kwargs):
        return export_dataset(self.crops, self.split_file, self.review_file, self.output, **kwargs)

    def change(self, path, mutation):
        value = json.loads(path.read_text(encoding="utf-8"))
        mutation(value)
        write_json(path, value)

    def test_roundtrip_and_dry_run(self):
        planned = self.export(dry_run=True)
        self.assertFalse(self.output.exists())
        exported = self.export()
        self.assertEqual(planned["dataset_fingerprint"], exported["dataset_fingerprint"])
        checked = inspect_dataset(self.output)
        self.assertEqual(checked["image_count"], 12)
        self.assertEqual(checked["source_group_cross_split_count"], 0)
        self.assertTrue(checked["data_ready"])

    def test_incomplete_or_stale_review_rejected(self):
        for field, value in (("visual_review_completed", False), ("grouping_review_completed", False),
                             ("crop_fingerprint", "stale"), ("accepted_ids", []), ("reviewer", "")):
            with self.subTest(field=field):
                original = self.review_file.read_bytes()
                self.change(self.review_file, lambda review: review.update({field: value}))
                with self.assertRaises(ValueError):
                    self.export()
                self.assertFalse(self.output.exists())
                self.review_file.write_bytes(original)

    def test_source_group_leakage_rejected(self):
        def mutate(split):
            train, val = split["splits"]["train"], split["splits"]["val"]
            train[0], val[0] = val[0], train[0]
        self.change(self.split_file, mutate)
        with self.assertRaisesRegex(ValueError, "cross splits"):
            self.export()

    def test_changed_labels_and_unsafe_paths_rejected(self):
        for key, value in (("label", "class_9"), ("output_file", "../outside.png")):
            with self.subTest(field=key):
                original = self.split_file.read_bytes()
                self.change(self.split_file, lambda split: split["splits"]["train"][0].update({key: value}))
                with self.assertRaises(ValueError):
                    self.export()
                self.split_file.write_bytes(original)

    def test_tampered_export_and_extra_files_rejected(self):
        exported = self.export()
        image = self.output / exported["splits"]["train"][0]["file"]
        original = image.read_bytes()
        image.write_bytes(b"wrong pixels")
        with self.assertRaises(ValueError):
            inspect_dataset(self.output)
        image.write_bytes(original)
        (self.output / "extra.txt").write_text("unexpected", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "extra files"):
            inspect_dataset(self.output)

    def test_overwrite_and_nested_output_rejected(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.export()
        with self.assertRaises(ValueError):
            export_dataset(self.crops, self.split_file, self.review_file, self.crops / "nested")

    def test_manifest_and_review_tampering_rejected(self):
        self.export()
        self.change(self.output / "manifest.json", lambda manifest: manifest.update(classes=["different"]))
        with self.assertRaises(ValueError):
            inspect_dataset(self.output)

    def test_changed_attached_audit_invalidates_export(self):
        from src.common import sha256
        audit = self.root / "audit.json"
        audit.write_text("{}", encoding="utf-8")
        self.change(self.review_file, lambda review: review.update(audit_file=str(audit), audit_sha256=sha256(audit)))
        self.export()
        audit.write_text('{"changed":true}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "audit attachment changed"):
            inspect_dataset(self.output)

    def test_training_source_class_confound_is_rejected(self):
        split = json.loads(self.split_file.read_text(encoding="utf-8"))
        domains = {row["id"]: "source_a" for rows in split["splits"].values() for row in rows}
        for row in split["splits"]["val"]:
            domains[row["id"]] = "held_out_only_source"
        self.change(self.review_file, lambda review: review.update(source_domains=domains, require_training_domain_coverage=True))
        with self.assertRaisesRegex(ValueError, "every class in training"):
            self.export()


if __name__ == "__main__":
    unittest.main()
