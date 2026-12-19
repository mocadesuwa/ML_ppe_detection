"""Unit tests for the read-only Round5 asset/version verifier (R5-08).

All fixtures use disposable temporary directories with synthetic files,
manifests, configs and weights; no real frozen data or production weights are
read or modified by these tests.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts import verify_r5_assets as v


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class VerifyR5AssetsTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()

    def write(self, relative: str, content: bytes | str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_bytes(content)
        return path

    def write_map(self, entries: list[dict], prefix_maps: list[dict] | None = None, **overrides) -> Path:
        payload = {
            "schema_version": "dataset_path_map_v1",
            "status": "applied",
            "dry_run": False,
            "not_applied": False,
            "entries": entries,
            "prefix_maps": prefix_maps or [],
        }
        payload.update(overrides)
        return self.write("dataset/path_map.v1.json", json.dumps(payload, ensure_ascii=False))

    def map_entry(self, source: str, stable: str, *, sha: str, size: int, entry_id: str = "e1", **extra) -> dict:
        payload = {
            "id": entry_id,
            "source_path": source,
            "stable_path": stable,
            "archive_path": None,
            "legacy_paths": [source],
            "sha256": sha,
            "bytes": size,
            "action": "move",
            "role": "raw_original",
            "edition": "course1000_v1_20261219",
        }
        payload.update(extra)
        return payload

    # -- 1. released / rollback weights -----------------------------------

    def test_release_weights_pass_and_sha_mismatch(self) -> None:
        specs = []
        for name, payload in (("face", b"face-bytes"), ("cls", b"cls-bytes"), ("reverse", b"rev")):
            rel = f"weights/{name}.bin"
            self.write(rel, payload)
            specs.append(
                {
                    "role": name,
                    "path": rel,
                    "sha256": _sha(payload),
                    "release_record": "docs/releases/production-2026-12-16.md",
                }
            )
        doc = " ".join(spec["sha256"] for spec in specs)
        self.write("docs/releases/production-2026-12-16.md", doc)
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(len(result["details"]["weights"]), 3)
        self.assertTrue(result["details"]["release_documents"][0]["exists"])

        # Tampered weight fails with a SHA mismatch.
        self.write("weights/cls.bin", b"tampered")
        result = v.check_release_weights(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("weight_sha_mismatch" in issue for issue in result["issues"]))

        # Missing weight and missing release-record hash both fail.
        self.write("weights/face.bin", b"face-bytes")
        self.write("weights/cls.bin", b"cls-bytes")
        self.write("docs/releases/production-2026-12-16.md", "empty record")
        result = v.check_release_weights(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("release_record_missing_sha" in issue for issue in result["issues"]))
        (self.root / "weights/reverse.bin").unlink()
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(any("weight_missing" in issue for issue in result["issues"]))

    # -- 2. frozen metadata ------------------------------------------------

    def test_frozen_metadata_sha_mismatch_and_missing(self) -> None:
        first = b"manifest-content"
        second = b"index-content"
        self.write("dataset/processed/course1000_v1_20261219/manifest.json", first)
        self.write("dataset/processed/course1000_v1_20261219/index.csv", second)
        specs = [
            {"name": "manifest", "path": "dataset/processed/course1000_v1_20261219/manifest.json", "sha256": _sha(first)},
            {"name": "index", "path": "dataset/processed/course1000_v1_20261219/index.csv", "sha256": _sha(second)},
        ]
        result = v.check_frozen_metadata(self.root, expected=specs)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["details"]["matched"], 2)

        self.write("dataset/processed/course1000_v1_20261219/manifest.json", b"changed")
        result = v.check_frozen_metadata(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("frozen_sha_mismatch" in issue for issue in result["issues"]))

        (self.root / "dataset/processed/course1000_v1_20261219/index.csv").unlink()
        result = v.check_frozen_metadata(self.root, expected=specs)
        self.assertTrue(any("frozen_file_missing" in issue for issue in result["issues"]))

    # -- 3. path_map -------------------------------------------------------

    def test_path_map_missing(self) -> None:
        result = v.verify_path_map(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("path_map_missing" in issue for issue in result["issues"]))

    def test_path_map_rejects_duplicate_stable_source_and_out_of_bounds(self) -> None:
        stable = self.write("dataset/raw/originals/a.jpg", b"a")
        entry = self.map_entry("old/a.jpg", "dataset/raw/originals/a.jpg", sha=_sha(b"a"), size=1)
        self.write_map([entry])
        result = v.verify_path_map(self.root)
        self.assertTrue(result["ok"], result["issues"])

        # Duplicate stable path across entries.
        self.write_map(
            [
                entry,
                self.map_entry("old/b.jpg", "dataset/raw/originals/a.jpg", sha=_sha(b"a"), size=1, entry_id="e2"),
            ]
        )
        result = v.verify_path_map(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("duplicate_stable_path" in issue for issue in result["issues"]))

        # Duplicate source path.
        self.write_map(
            [
                entry,
                self.map_entry("old/a.jpg", "dataset/raw/originals/b.jpg", sha=_sha(b"a"), size=1, entry_id="e2"),
            ]
        )
        result = v.verify_path_map(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("duplicate_source_path" in issue for issue in result["issues"]))

        # Out-of-bounds paths in entries and prefix_maps.
        for field, bad_value in (
            ("source_path", "../escape.jpg"),
            ("source_path", "/absolute/x.jpg"),
            ("stable_path", "C:/windows/x.jpg"),
            ("archive_path", "dataset/../escape.jpg"),
        ):
            bad = dict(entry)
            bad[field] = bad_value
            self.write_map([bad])
            result = v.verify_path_map(self.root)
            self.assertFalse(result["ok"], field)
            self.assertTrue(any("unsafe_path" in issue for issue in result["issues"]), result["issues"])
        self.write_map(
            [entry],
            prefix_maps=[{"prefix": "../bad", "target_prefix": ".archive/x", "exclude": []}],
        )
        result = v.verify_path_map(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("unsafe_prefix" in issue for issue in result["issues"]))
        with self.assertRaises(v.VerificationError):
            v.resolve_logical_path(self.root, {"entries": [], "prefix_maps": []}, "../outside.jpg")
        _ = stable

    def test_path_map_status_sha_counts_and_prefix_target(self) -> None:
        payload = b"x"
        entry = self.map_entry("old/a.jpg", "dataset/raw/originals/a.jpg", sha=_sha(payload), size=1)
        self.write("dataset/raw/originals/a.jpg", payload)
        path = self.write_map([entry], prefix_maps=[{"prefix": "dataset/interim/gone", "target_prefix": ".archive/gone", "exclude": []}])
        # Prefix target missing when requested.
        result = v.verify_path_map(self.root, check_prefix_targets=True)
        self.assertFalse(result["ok"])
        self.assertTrue(any("prefix_target_missing" in issue for issue in result["issues"]))
        # Status/not_applied/dry_run/SHA/count mismatches.
        result = v.verify_path_map(self.root, expected_sha="0" * 64)
        self.assertTrue(any("path_map_sha_mismatch" in issue for issue in result["issues"]))
        self.write_map([entry], status="planned", counts={"entries": 99})
        result = v.verify_path_map(self.root, expected_counts={"entries": 1})
        self.assertFalse(result["ok"])
        self.assertTrue(any("status_not_applied" in issue for issue in result["issues"]))
        self.assertTrue(any("declared_entries_mismatch" in issue for issue in result["issues"]))
        self.assertTrue(any("count_mismatch" in issue for issue in result["issues"]))
        _ = path

    # -- mapped manifest resolver -----------------------------------------

    def test_mapped_manifest_resolution_sample_and_mismatches(self) -> None:
        alpha = b"alpha"
        beta = b"beta"
        gamma = b"gamma"
        self.write("dataset/raw/originals/a.jpg", alpha)
        self.write("dataset/processed/keep.jpg", beta)
        self.write(".archive/2026-12-19-r5-dataset-regroup/dataset/interim/x/c.dat", gamma)
        entries = [
            self.map_entry(
                "dataset/interim/old/a.jpg",
                "dataset/raw/originals/a.jpg",
                sha=_sha(alpha),
                size=len(alpha),
                legacy_paths=["dataset/interim/old/a.jpg"],
            )
        ]
        prefix_maps = [
            {
                "prefix": "dataset/interim/x",
                "target_prefix": ".archive/2026-12-19-r5-dataset-regroup/dataset/interim/x",
                "mode": "archive",
                "exclude": [],
            }
        ]
        self.write_map(entries, prefix_maps=prefix_maps)
        path_map = json.loads((self.root / "dataset/path_map.v1.json").read_text(encoding="utf-8"))
        manifest = {
            "records": [
                {"uid": "r1", "path": "dataset/interim/old/a.jpg", "sha256": _sha(alpha), "bytes": len(alpha), "split": "train", "label": "wearing"},
                {"uid": "r2", "path": "dataset/processed/keep.jpg", "sha256": _sha(beta), "bytes": len(beta), "split": "val", "label": "not_wearing"},
            ],
            "fixed_regression_items": [
                {"uid": "r3", "path": "dataset/interim/x/c.dat", "sha256": _sha(gamma), "bytes": len(gamma), "split": "test"}
            ],
        }
        self.write("dataset/processed/course1000_v1_20261219/manifest.json", json.dumps(manifest))
        result = v.verify_mapped_manifest(
            self.root,
            path_map,
            manifest_rel="dataset/processed/course1000_v1_20261219/manifest.json",
            extra_records_key="fixed_regression_items",
            expected_count=3,
        )
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["details"]["checked_records"], 3)
        self.assertEqual(result["details"]["resolved_samples"][0]["resolved_path"], "dataset/raw/originals/a.jpg")
        self.assertEqual(result["details"]["resolved_samples"][1]["resolved_path"], "dataset/processed/keep.jpg")
        self.assertIn("dataset/interim/x/c.dat", json.dumps(result["details"]))

        # Deterministic sample mode checks only N records.
        result = v.verify_mapped_manifest(
            self.root,
            path_map,
            manifest_rel="dataset/processed/course1000_v1_20261219/manifest.json",
            extra_records_key="fixed_regression_items",
            resolver_limit=2,
        )
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["details"]["checked_records"], 2)
        self.assertTrue(result["details"]["sampling_truncated"])

        # Tampered file content -> size/SHA mismatch; missing file -> missing.
        self.write("dataset/raw/originals/a.jpg", b"z")
        result = v.verify_mapped_manifest(
            self.root,
            path_map,
            manifest_rel="dataset/processed/course1000_v1_20261219/manifest.json",
            extra_records_key="fixed_regression_items",
        )
        self.assertFalse(result["ok"])
        self.assertTrue(any("size_mismatch" in issue for issue in result["issues"]))
        self.assertTrue(any("sha_mismatch" in issue for issue in result["issues"]))
        (self.root / "dataset/processed/keep.jpg").unlink()
        result = v.verify_mapped_manifest(
            self.root,
            path_map,
            manifest_rel="dataset/processed/course1000_v1_20261219/manifest.json",
            extra_records_key="fixed_regression_items",
        )
        self.assertTrue(any("path_resolution_failed" in issue for issue in result["issues"]))
        self.assertGreaterEqual(result["details"]["missing_count"], 1)

    # -- 4. M4 candidate ---------------------------------------------------

    def test_m4_candidate_absent_from_weights(self) -> None:
        payload = b"candidate-weight-bytes"
        self.write("results/course1000_e06_seed123/formal/weights/best.pt", payload)
        self.write("weights/.gitkeep", b"")
        candidate_sha = _sha(payload)
        result = v.check_m4_candidate(self.root, candidate_sha=candidate_sha)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["details"]["weights_files_scanned"], 1)
        self.assertEqual(result["details"]["candidate_sha_found_in_weights"], [])

        # Copying the candidate into weights/ is detected.
        self.write("weights/copied-best.pt", payload)
        result = v.check_m4_candidate(self.root, candidate_sha=candidate_sha)
        self.assertFalse(result["ok"])
        self.assertTrue(any("m4_candidate_sha_found_in_weights" in issue for issue in result["issues"]))
        (self.root / "weights/copied-best.pt").unlink()

        # Wrong candidate SHA and missing result directory are detected.
        self.write("results/course1000_e06_seed123/formal/weights/best.pt", b"other")
        result = v.check_m4_candidate(self.root, candidate_sha=candidate_sha)
        self.assertFalse(result["ok"])
        self.assertTrue(any("m4_candidate_sha_mismatch" in issue for issue in result["issues"]))
        self.write("results/course1000_e06_seed123/formal/weights/best.pt", payload)
        import shutil

        shutil.rmtree(self.root / "results/course1000_e06_seed123")
        result = v.check_m4_candidate(self.root, candidate_sha=candidate_sha)
        self.assertFalse(result["ok"])
        self.assertTrue(any("m4_result_dir_missing" in issue for issue in result["issues"]))

    # -- 5. git protection / ignore rules ----------------------------------

    def test_gitignore_rules_and_tracked_files(self) -> None:
        complete = "\n".join(
            [
                "/dataset/",
                "/.archive/",
                "/.cache/",
                "weights/*",
                "!weights/.gitkeep",
                "results/*",
                "!results/.gitkeep",
                "/docs/change_logs/",
            ]
        )
        self.write(".gitignore", complete + "\n")
        result = v.check_gitignore(self.root)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["warnings"], [])

        # Missing ignore rule for weights/results fails.
        self.write(".gitignore", complete.replace("weights/*\n", "").replace("!weights/.gitkeep\n", "") + "\n")
        result = v.check_gitignore(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("gitignore_missing_rule_for: weights/" in issue for issue in result["issues"]))
        self.write(".gitignore", complete.replace("results/*\n", "").replace("!results/.gitkeep\n", "") + "\n")
        result = v.check_gitignore(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("gitignore_missing_rule_for: results/" in issue for issue in result["issues"]))

        # Missing negation is a warning, not a silent pass.
        self.write(".gitignore", complete.replace("!weights/.gitkeep\n", "") + "\n")
        result = v.check_gitignore(self.root)
        self.assertTrue(result["ok"])
        self.assertTrue(any("negation" in warning for warning in result["warnings"]))

        tracked = [".gitignore", "weights/.gitkeep", "results/.gitkeep", "docs/data_sources/README.md"]
        result = v.check_tracked_files(tracked)
        self.assertTrue(result["ok"], result["issues"])
        violations = v.check_tracked_files(
            tracked + ["dataset/path_map.v1.json", "weights/best.pt", "results/run.json", ".archive/x", "docs/change_logs/log.md"]
        )
        self.assertFalse(violations["ok"])
        paths = {item["path"] for item in violations["details"]["violations"]}
        self.assertEqual(
            paths,
            {
                "dataset/path_map.v1.json",
                "weights/best.pt",
                "results/run.json",
                ".archive/x",
                "docs/change_logs/log.md",
            },
        )

    # -- 6. configs / R5 naming -------------------------------------------

    def write_valid_configs(self) -> None:
        self.write("configs/goggles_yolo.yaml", "name: null\n")
        self.write(
            "configs/local.example.yaml",
            "train:\n  name: null\nface_train:\n  name: null\nface_val:\n  name: null\n",
        )
        for filename in v.REQUIRED_COURSE1000_CONFIGS:
            stem = filename[:-5]
            stage = "E" + stem.split("_", 1)[0][1:]
            name = "course1000_" + stem
            text = f"name: {name}\nstage: {stage}\n"
            if stage == "E06":
                seed = int(stem.rsplit("seed", 1)[1])
                text += f"seed: {seed}\n"
            self.write(f"configs/experiments/course1000/{filename}", text)

    def write_r5_evidence(self, *, selected_e08: bool = False, draft_name: str | None = None) -> None:
        draft_name = draft_name or "course1000_r5_e07_augment_v1_s42"
        self.write(
            "dataset/interim/codebuddy1/round5/R5_05_06_training/configs_drafts/e07_augment_r5.yaml",
            "\n".join(
                [
                    f"name: {draft_name}",
                    "stage: E07",
                    "experiment_id: E07",
                    "seed: 42",
                    "draft_only: true",
                    "planned_seed_names:",
                    '  "42": course1000_r5_e07_augment_v1_s42',
                    '  "123": course1000_r5_e07_augment_v1_s123',
                    '  "777": course1000_r5_e07_augment_v1_s777',
                ]
            )
            + "\n",
        )
        self.write(
            "dataset/interim/codebuddy1/round5/R5_05_06_training/progress.json",
            json.dumps(
                {
                    "confirmed_decisions_and_data_dependencies": {
                        "E08": {
                            "selected": selected_e08,
                            "status": "hold_do_not_run",
                            "gpu_hours": 0,
                        }
                    }
                }
            ),
        )

    def test_missing_config_and_explicit_name_validation(self) -> None:
        self.write_valid_configs()
        result = v.check_configs(self.root, r5_evidence_rel=None)
        self.assertTrue(result["ok"], result["issues"])

        # Missing required config fails.
        (self.root / "configs/experiments/course1000/e03_tight_crop.yaml").unlink()
        result = v.check_configs(self.root, r5_evidence_rel=None)
        self.assertFalse(result["ok"])
        self.assertTrue(any("required_config_missing" in issue for issue in result["issues"]))

        # Experimental names must be explicit: auto/debug is rejected.
        self.write_valid_configs()
        self.write("configs/experiments/course1000/e01_baseline.yaml", "name: auto\nstage: E01\n")
        result = v.check_configs(self.root, r5_evidence_rel=None)
        self.assertFalse(result["ok"])
        self.assertTrue(any("auto_or_debug" in issue for issue in result["issues"]))

        # Base/local config auto names are rejected too.
        self.write_valid_configs()
        self.write("configs/local.example.yaml", "train:\n  name: auto\n")
        result = v.check_configs(self.root, r5_evidence_rel=None)
        self.assertFalse(result["ok"])
        self.assertTrue(any("local.example.yaml.train.name" in issue for issue in result["issues"]))

        # Duplicate experiment name is rejected.
        self.write_valid_configs()
        self.write("configs/experiments/course1000/e02_augment.yaml", "name: course1000_e01_baseline\nstage: E02\n")
        result = v.check_configs(self.root, r5_evidence_rel=None)
        self.assertFalse(result["ok"])
        self.assertTrue(any("config_name_duplicate" in issue for issue in result["issues"]))

        # E08 config must not be selected.
        self.write_valid_configs()
        self.write(
            "configs/experiments/course1000/e08_crop_hold.yaml",
            "name: course1000_e08_crop_hold\nstage: E08\n",
        )
        result = v.check_configs(self.root, r5_evidence_rel=None)
        self.assertFalse(result["ok"])
        self.assertTrue(any("e08_must_not_be_selected" in issue for issue in result["issues"]))

    def test_r5_experiment_name_convention(self) -> None:
        parsed = v.validate_r5_experiment_name("course1000_r5_e07_augment_v1_s42")
        self.assertEqual((parsed["stage"], parsed["seed_suffix"]), ("E07", 42))
        parsed = v.validate_r5_experiment_name("course1000_r5_e12_combo_v2_s777")
        self.assertEqual((parsed["stage"], parsed["seed_suffix"]), ("E12", 777))
        for bad in (
            "auto",
            "debug_001",
            "Course1000_r5_e07_augment_v1_s42",
            "course1000_r5_e07_augment_v1",
            "course1000_r5_e08_crop_v2_s42",
            "course1000_r5_e07_augment_v1_s042",
            "../course1000_r5_e07_augment_v1_s42",
        ):
            with self.assertRaises(ValueError, msg=bad):
                v.validate_r5_experiment_name(bad)
        # Structural E08 check is possible only with the explicit override.
        parsed = v.validate_r5_experiment_name("course1000_r5_e08_crop_v2_s42", allow_e08=True)
        self.assertEqual(parsed["stage"], "E08")

    def test_r5_draft_config_and_e08_not_selected_progress(self) -> None:
        self.write_valid_configs()
        self.write_r5_evidence()
        result = v.check_configs(self.root)
        self.assertTrue(result["ok"], result["issues"])
        self.assertFalse(result["details"]["e08_selected"])
        self.assertEqual(result["details"]["r5_checks"]["e08_decision"]["selected"], False)

        # Draft using E08 / auto name fails.
        self.write_r5_evidence(draft_name="course1000_r5_e08_crop_v2_s42")
        result = v.check_configs(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("r5_draft_name_invalid" in issue for issue in result["issues"]))

        # Progress claiming E08 selected fails.
        self.write_r5_evidence(selected_e08=True)
        result = v.check_configs(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("r5_e08_not_selected_check_failed" in issue for issue in result["issues"]))

    # -- 7. dry-run / output guard ----------------------------------------

    def test_output_guard_and_dry_run_no_writes(self) -> None:
        self.write_valid_configs()
        manifest, written = v.generate_and_maybe_write(
            self.root,
            output_dir=None,
            skip_git=True,
            skip_resolver=True,
            check_release_docs=False,
            r5_evidence_rel=None,
        )
        self.assertEqual(written, [])
        self.assertEqual(manifest["schema"], v.SCHEMA_VERSION)
        self.assertFalse(any(self.root.rglob("asset_version_manifest.json")))
        self.assertFalse(any(self.root.rglob("asset_version_report.md")))

        allowed = v.resolve_output_dir(self.root, v.DEFAULT_OUTPUT_DIR_REL)
        self.assertTrue(str(allowed).replace("\\", "/").endswith(v.DEFAULT_OUTPUT_DIR_REL))
        external = self.base / "external-report"
        self.assertEqual(v.resolve_output_dir(self.root, external), external.resolve())
        for bad in ("dataset/other", "docs/out", "weights", "results/out", "scripts/out"):
            with self.assertRaises(ValueError, msg=bad):
                v.resolve_output_dir(self.root, bad)

        written_files = v.write_reports(manifest, external)
        self.assertEqual(len(written_files), 2)
        self.assertTrue((external / "asset_version_manifest.json").is_file())
        self.assertTrue((external / "asset_version_report.md").is_file())
        parsed = json.loads((external / "asset_version_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed["schema"], v.SCHEMA_VERSION)
        self.assertIn("overall_status", parsed)
        self.assertIn("code_version", parsed)
        self.assertIn("Round5 R5-08", (external / "asset_version_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
