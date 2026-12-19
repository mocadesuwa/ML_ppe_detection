"""Unit tests for course1000 report DS-REF-01 path cleanup and safety boundaries."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import course1000_report as report


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class Course1000ReportSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()

    def test_output_dir_defaults_to_dry_run_and_restricts_written_trees(self) -> None:
        self.assertEqual(report.DRY_RUN, True)
        allowed = self.root / report.REPORT_OUTPUT_ALLOWED_REL
        self.assertEqual(allowed.name, "validation")
        self.assertEqual(report._guard_output_dir(allowed, root=self.root), allowed.resolve())
        for child in (
            allowed / "report_fix",
            allowed / "report_test" / "nested" / "run",
            allowed / "other",
        ):
            with self.subTest(child=child):
                self.assertEqual(report._guard_output_dir(child, root=self.root), child.resolve())
        external = self.base / "external-report"
        self.assertEqual(report._guard_output_dir(external, root=self.root), external.resolve())
        for relative in (
            "dataset/interim/codebuddy1/round4/M4_train",
            "dataset",
            ".archive/2026-12-19-r5-dataset-regroup",
            "results/course1000_e06_seed123",
            "weights",
            "docs/out",
            ".cache/dataset_work/temporary/out",
            ".cache/dataset_work/conversion/out",
            ".cache/dataset_work/validation_evil/out",
            ".cache/other",
        ):
            with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, "validation"):
                report._guard_output_dir(self.root / relative, root=self.root)

    def test_emit_helpers_do_not_write_in_dry_run_mode(self) -> None:
        planned_before = list(report.PLANNED_OUTPUTS)
        try:
            with patch.object(report, "DRY_RUN", True), patch.object(report, "OUT", None):
                report.PLANNED_OUTPUTS = []
                report._emit_json("progress.json", {"ok": True})
                report._emit_text("REPORT.md", "text\n")
            self.assertEqual(report.PLANNED_OUTPUTS, ["progress.json", "REPORT.md"])
            self.assertEqual([path for path in self.base.rglob("*") if path.is_file()], [])
        finally:
            report.PLANNED_OUTPUTS = planned_before

    def test_default_evidence_and_crops_are_not_hardcoded_to_old_interim(self) -> None:
        old_root = Path(report.ROOT)
        try:
            with patch.object(report, "ROOT", self.root):
                self.assertIsNone(report._resolve_default_evidence_root(False))
                self.assertIsNone(report._resolve_default_crops_root(False))
                missing_legacy = self.root / "old" / "M4_train" / "manifest_audit.json"
                with patch.object(report, "_legacy_resolve_read", return_value=missing_legacy):
                    self.assertIsNone(report._resolve_default_evidence_root(True))
                missing_legacy.parent.mkdir(parents=True)
                missing_legacy.write_text("{}", encoding="utf-8")
                with patch.object(report, "_legacy_resolve_read", return_value=missing_legacy):
                    self.assertEqual(report._resolve_default_evidence_root(True), missing_legacy.parent)
                versions_path = self.root / "dataset/metadata/versions.json"
                versions_path.parent.mkdir(parents=True)
                evidence_dir = self.root / "dataset/metadata/m4_evidence"
                crops_dir = self.root / "dataset/metadata/m4_crops"
                evidence_dir.mkdir()
                crops_dir.mkdir()
                versions_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "dataset_versions_v1",
                            "paths": {
                                "m4_train_evidence": "dataset/metadata/m4_evidence",
                                "eye_crops": "dataset/metadata/m4_crops",
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(report._resolve_default_evidence_root(False), evidence_dir)
                self.assertEqual(report._resolve_default_crops_root(False), crops_dir)
        finally:
            self.assertEqual(report.ROOT, old_root)

    def test_help_documents_default_dry_run_and_safe_output(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as error:
            report.main(["--help"])
        self.assertEqual(error.exception.code, 0)
        text = output.getvalue()
        self.assertIn("--dry-run", text)
        self.assertIn("--legacy-reproduction", text)
        self.assertIn(".cache/dataset_work/validation/", text)
        self.assertNotIn("report_test", text)
        self.assertIn("Omit for default", text)
        self.assertIn("dry-run", text)

    def test_legacy_reproduction_fields_only_with_flag_and_existing_data(self) -> None:
        old_rel = "dataset/interim/eye_crops/course1000_e01_baseline/crop_manifest.json"
        old_path = self.root / old_rel
        self.assertIsNone(
            report._reproduction_path_if_present(old_rel, False, root=self.root)
        )
        self.assertIsNone(
            report._reproduction_path_if_present(old_rel, True, root=self.root)
        )
        _write_text(old_path, "{}")
        gated = report._reproduction_path_if_present(old_rel, False, root=self.root)
        self.assertIsNone(gated)
        visible = report._reproduction_path_if_present(old_rel, True, root=self.root)
        self.assertIsNotNone(visible)
        self.assertTrue(visible["historical_reproduction"])
        self.assertEqual(visible["relative_path"], old_rel)
        self.assertIsNone(report._historical_reproduction_block(False, root=self.root))
        self.assertIsNotNone(report._historical_reproduction_block(True, root=self.root))
        empty = self.base / "empty-repo"
        empty.mkdir()
        self.assertIsNone(report._historical_reproduction_block(True, root=empty))
        (self.root / report.REPRO_EVIDENCE_LOGICAL / "logs").mkdir(parents=True, exist_ok=True)
        (self.root / report.REPRO_CROPS_LOGICAL).mkdir(parents=True, exist_ok=True)
        block = report._historical_reproduction_block(True, root=self.root)
        self.assertIsNotNone(block)
        self.assertTrue(block["historical"])
        self.assertIn("evidence_root", block["entries"])
        self.assertTrue(block["entries"]["evidence_root"]["historical_reproduction"])

    def test_historical_command_paths_are_redacted(self) -> None:
        command = (
            ".venv\\Scripts\\python.exe -X utf8 -m scripts.course1000_experiments classify-crops "
            "--weights results/course1000_e04_hard_negative/formal/weights/best.pt "
            "--crop-root dataset/interim/eye_crops/course1000_e04_hard_negative "
            "--out results/course1000_e04_hard_negative/classifier_val_crops_clean_code.json"
        )
        sanitized, changed = report._sanitize_historical_command(command)
        self.assertTrue(changed)
        self.assertNotIn("dataset/interim", sanitized)
        self.assertNotIn("eye_crops", sanitized)
        self.assertIn("<historical-old-path>", sanitized)
        self.assertIn("results/course1000_e04_hard_negative/formal/weights/best.pt", sanitized)

    def test_sanitize_sha_manifest_replaces_legacy_manifest_paths(self) -> None:
        layout = {
            "frozen_manifest": "dataset/metadata/versions/course1000_v1_20261219/manifest.json",
            "derived_manifest": "dataset/metadata/versions/course1000_v1_20261219_yolo/manifest.json",
        }
        old_frozen = "dataset/processed/course1000_v1_20261219/manifest.json"
        old_derived = "dataset/processed/course1000_v1_20261219_yolo/manifest.json"
        manifest = {
            "frozen_manifest": {
                "path": old_frozen,
                "sha256": "f" * 64,
                "expected": "f" * 64,
            },
            "derived_manifest": {
                "path": old_derived,
                "sha256": "d" * 64,
                "expected": "d" * 64,
            },
        }
        cleaned = report._sanitize_sha_manifest(manifest, layout, root=self.root)
        self.assertEqual(cleaned["frozen_manifest"]["path"], layout["frozen_manifest"])
        self.assertEqual(cleaned["derived_manifest"]["path"], layout["derived_manifest"])
        self.assertEqual(cleaned["frozen_manifest"]["sha256"], "f" * 64)
        serialized = json.dumps(cleaned, ensure_ascii=False)
        self.assertNotIn("dataset/processed", serialized)
        self.assertNotIn("historical_reproduction", cleaned["frozen_manifest"])
        _write_text(self.root / old_frozen, "historical")
        legacy = report._sanitize_sha_manifest(
            manifest, layout, legacy_reproduction=True, root=self.root
        )
        self.assertTrue(legacy["frozen_manifest"]["historical_reproduction"]["historical_reproduction"])
        self.assertNotIn("historical_reproduction", legacy["derived_manifest"])
        no_layout = report._sanitize_sha_manifest(manifest, None, root=self.root)
        self.assertNotIn("path", no_layout["frozen_manifest"])
        self.assertNotIn("dataset/processed", json.dumps(no_layout, ensure_ascii=False))

    def test_prepare_metadata_keeps_current_paths_and_removes_legacy_crop_manifest(self) -> None:
        eval_meta = report._prepare_eval_meta(
            {"weights_path": str(self.root / "weights" / "model.pt"), "split": "val"},
            root=self.root,
        )
        self.assertEqual(eval_meta["weights_path"], "weights/model.pt")
        record = self.root / "results/course1000_e01_baseline/crop_build_record.json"
        _write_text(record, "{}")
        old_crop_manifest = self.root / "dataset/interim/eye_crops/course1000_e01_baseline/crop_manifest.json"
        meta = {
            "weights_path": str(self.root / "results/course1000_e01_baseline/formal/weights/best.pt"),
            "crop_manifest": str(old_crop_manifest),
            "crop_manifest_sha256": "a" * 64,
            "device": "cpu",
        }
        cleaned = report._prepare_crop_meta("E01", meta, root=self.root)
        self.assertEqual(
            cleaned["weights_path"], "results/course1000_e01_baseline/formal/weights/best.pt"
        )
        self.assertEqual(
            cleaned["crop_build_record"], "results/course1000_e01_baseline/crop_build_record.json"
        )
        self.assertNotIn("crop_manifest", cleaned)
        self.assertNotIn("dataset/interim", json.dumps(cleaned, ensure_ascii=False))
        self.assertNotIn("historical_reproduction_crop_manifest", cleaned)
        _write_text(old_crop_manifest, "{}")
        legacy = report._prepare_crop_meta(
            "E01", meta, legacy_reproduction=True, root=self.root
        )
        self.assertTrue(
            legacy["historical_reproduction_crop_manifest"]["historical_reproduction"]
        )

    def test_source_path_uses_current_layout_and_history_is_gated(self) -> None:
        _write_text(
            self.root / "dataset/goggles/manifest.csv",
            "uid,sha256,original_sha256,display_sha256_expected,display_path,label,split\n"
            "U1,abc,abc,abc,dataset/goggles/val/wearing/a.jpg,wearing,val\n",
        )
        _write_text(self.root / "dataset/goggles/val/wearing/a.jpg", "image")
        index = report._load_current_goggles_index(
            self.root, layout={"goggles_manifest": "dataset/goggles/manifest.csv"}
        )
        entry = {
            "uid": "U1",
            "source_sha256": "abc",
            "source_path": "dataset/interim/old/a.jpg",
        }
        cleaned = report._sanitize_source_fields(
            entry, index, legacy_reproduction=False, root=self.root
        )
        self.assertEqual(cleaned["source_path"], "dataset/goggles/val/wearing/a.jpg")
        self.assertNotIn("historical_source_path", cleaned)
        self.assertNotIn("dataset/interim", json.dumps(cleaned, ensure_ascii=False))
        missing_legacy = report._sanitize_source_fields(
            entry, index, legacy_reproduction=True, root=self.root
        )
        self.assertNotIn("historical_source_path", missing_legacy)
        old_source = self.root / "dataset/interim/old/a.jpg"
        _write_text(old_source, "old")
        legacy = report._sanitize_source_fields(
            entry, index, legacy_reproduction=True, root=self.root
        )
        self.assertTrue(legacy["historical_source_path"]["historical_reproduction"])
        unresolved = report._sanitize_source_fields(
            {"uid": "unknown", "source_sha256": "missing", "source_path": "dataset/interim/old/x.jpg"},
            index,
            root=self.root,
        )
        self.assertIsNone(unresolved["source_path"])
        self.assertNotIn("dataset/interim", json.dumps(unresolved, ensure_ascii=False))

    def test_validate_current_layout_checks_metadata_and_manifest_hashes(self) -> None:
        frozen_path = (
            self.root / "dataset/metadata/versions/course1000_v1_20261219/manifest.json"
        )
        derived_path = (
            self.root / "dataset/metadata/versions/course1000_v1_20261219_yolo/manifest.json"
        )
        _write_text(frozen_path, "{\"frozen\": true}\n")
        _write_text(derived_path, "{\"derived\": true}\n")
        frozen_sha = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
        derived_sha = hashlib.sha256(derived_path.read_bytes()).hexdigest()
        for rel in (
            "dataset/goggles/manifest.csv",
            "dataset/goggles/groups.json",
            "dataset/originals/sources.csv",
            "dataset/originals/licenses.json",
            "dataset/faces/data.yaml",
        ):
            _write_text(self.root / rel, "x\n")
        versions = {
            "schema_version": "dataset_versions_v1",
            "active": {"course1000": "course1000_v1_20261219"},
            "active_versions": {
                "course1000_v1_20261219": {
                    "frozen_snapshot_dir": "dataset/metadata/versions/course1000_v1_20261219/",
                    "source_manifest_sha256": frozen_sha,
                    "targets": {
                        "goggles_manifest": "dataset/goggles/manifest.csv",
                        "goggles_groups": "dataset/goggles/groups.json",
                        "faces_data_yaml": "dataset/faces/data.yaml",
                        "originals_sources": "dataset/originals/sources.csv",
                        "originals_licenses": "dataset/originals/licenses.json",
                    },
                }
            },
            "source_freeze_manifests": {
                "course1000_v1_20261219_yolo": {
                    "snapshot_dir": "dataset/metadata/versions/course1000_v1_20261219_yolo/"
                }
            },
        }
        versions_path = self.root / "dataset/metadata/versions.json"
        _write_text(versions_path, json.dumps(versions))
        paths = report._validate_current_layout(
            self.root,
            expected_frozen_sha=frozen_sha,
            expected_derived_sha=derived_sha,
        )
        self.assertEqual(
            paths["frozen_manifest"],
            "dataset/metadata/versions/course1000_v1_20261219/manifest.json",
        )
        self.assertEqual(
            paths["derived_metadata_dir"], "dataset/metadata/versions/course1000_v1_20261219_yolo"
        )
        with self.assertRaises(report.DatasetLayoutError):
            report._validate_current_layout(
                self.root,
                expected_frozen_sha="0" * 64,
                expected_derived_sha=derived_sha,
            )
        versions["active"]["course1000"] = "unexpected_version"
        _write_text(versions_path, json.dumps(versions))
        with self.assertRaises(report.DatasetLayoutError):
            report._validate_current_layout(
                self.root,
                expected_frozen_sha=frozen_sha,
                expected_derived_sha=derived_sha,
            )


if __name__ == "__main__":
    unittest.main()
