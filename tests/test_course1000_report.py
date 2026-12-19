"""Unit tests for DS-REF-01 report-output safety and default path boundaries."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import course1000_report as report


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
        self.assertEqual(report._guard_output_dir(allowed, root=self.root), allowed.resolve())
        child = allowed / "nested" / "run"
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
            ".cache/dataset_work/validation/other",
        ):
            with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, "report_test"):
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
        self.assertIn(".cache/dataset_work/validation/report_test", text)
        self.assertIn("Omit for default", text)
        self.assertIn("dry-run", text)


if __name__ == "__main__":
    unittest.main()
