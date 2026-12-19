"""Unit tests for the DS-REF-01 aligned Round5 asset/version verifier.

All fixtures use disposable temporary directories with synthetic files,
manifests, metadata, configs and weights; no real frozen data or production
weights are read or modified by these tests.
"""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import verify_r5_assets as v


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha(path.read_bytes())


FIXTURE_ARCHIVE_ROOT = ".archive/video/round10/nonweb_snapshot"
FIXTURE_ARCHIVE_MANIFEST = b'{"schema":"fixture-archive-manifest"}'
FIXTURE_ARCHIVE_VERIFY = b'{"schema":"fixture-archive-verify","verified":true}'
FIXTURE_FROZEN_REAL = b"frozen-m5-real-clip-manifest"
FIXTURE_FROZEN_M5B = b"frozen-m5b-clip-manifest"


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

    # -- 1. single-demo released weights / offline archive ----------------

    def _release_weights_fixture(self) -> tuple[list[dict], dict]:
        payloads = {
            "weights/face.onnx": b"face-bytes",
            "weights/goggles.pt": b"demo-cls-bytes",
            "weights/reverse.pt": b"rev",
            "weights/goggles-yolo11n-cls-reverse-v1.pt": b"rollback-bytes",
            "weights/yolov8n-face.onnx": b"face-bytes",
            "weights/goggles-yolo11n-cls-course300.pt": b"course300-cls-bytes",
            "weights/goggles-reverse-type.pt": b"rev",
            "weights/yolo11n.pt": b"yolo11n-bytes",
            "weights/yolo26n.pt": b"yolo26n-bytes",
        }
        legacy_sources = {
            "weights/face.onnx": "weights/yolov8n-face.onnx",
            "weights/reverse.pt": "weights/goggles-reverse-type.pt",
        }
        rollback_sha = _sha(payloads["weights/goggles-yolo11n-cls-reverse-v1.pt"])
        previous_default_sha = _sha(payloads["weights/goggles-yolo11n-cls-course300.pt"])
        face_sha = _sha(payloads["weights/face.onnx"])
        reverse_sha = _sha(payloads["weights/reverse.pt"])
        for name, value in (
            ("OFFLINE_ROLLBACK_SHA", rollback_sha),
            ("PREVIOUS_DEFAULT_CLASSIFIER_SHA", previous_default_sha),
            ("FIXED_FACE_SHA", face_sha),
            ("FIXED_REVERSE_SHA", reverse_sha),
        ):
            patcher = patch.object(v, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        for canonical in ("weights/face.onnx", "weights/goggles.pt", "weights/reverse.pt"):
            self.write(canonical, payloads[canonical])
        self.write("weights/.gitkeep", b"")
        self.write("weights/README.md", "# fixture weights\n")
        archive_files = []
        for canonical, legacy in legacy_sources.items():
            name = Path(legacy).name
            archived = f"{v.OFFLINE_ARCHIVE_REL}/{name}"
            self.write(legacy, payloads[legacy])
            self.write(archived, payloads[legacy])
            (self.root / legacy).unlink()
            archive_files.append(
                {
                    "original_path": legacy,
                    "archived_path": archived,
                    "bytes": len(payloads[legacy]),
                    "sha256": _sha(payloads[legacy]),
                    "reason": "legacy alias copy",
                    "restore_method": "Copy-Item ...",
                }
            )
        # Previous demo default / formal course300 classifier stays offline (not an E06 alias).
        previous_legacy = "weights/goggles-yolo11n-cls-course300.pt"
        previous_archived = f"{v.OFFLINE_ARCHIVE_REL}/goggles-yolo11n-cls-course300.pt"
        self.write(previous_archived, payloads[previous_legacy])
        archive_files.append(
            {
                "original_path": previous_legacy,
                "archived_path": previous_archived,
                "bytes": len(payloads[previous_legacy]),
                "sha256": previous_default_sha,
                "reason": "previous default / production course300 classifier",
                "restore_method": "Copy-Item ...",
            }
        )
        for name in (
            "goggles-yolo11n-cls-reverse-v1.pt",
            "yolo11n.pt",
            "yolo26n.pt",
        ):
            original = f"weights/{name}"
            archived = f"{v.OFFLINE_ARCHIVE_REL}/{name}"
            self.write(archived, payloads[original])
            archive_files.append(
                {
                    "original_path": original,
                    "archived_path": archived,
                    "bytes": len(payloads[original]),
                    "sha256": _sha(payloads[original]),
                    "reason": "offline evidence",
                    "restore_method": "Copy-Item ...",
                }
            )
        self.write(
            v.OFFLINE_CHECKSUMS_REL,
            json.dumps({"schema_version": 1, "files": archive_files}),
        )
        manifest = {
            "schema_version": 1,
            "release": {
                "id": "course1000-e06-seed123-demo",
                "label": "course1000-e06-seed123-demo",
                "status": "demo_selection_not_production",
                "published": "2026-12-19",
                "model_name": "fixture",
                "architecture": "fixture",
                "training_dataset": {"id": "course1000_v1_20261219", "label": "course1000_v1_20261219"},
                "notes": "fixture demo selection",
            },
            "weights": [
                {
                    "role": "demo",
                    "component": component,
                    "id": component,
                    "path": canonical,
                    "legacy_paths": [legacy_sources[canonical]] if canonical in legacy_sources else [],
                    "sha256": _sha(payloads[canonical]),
                    "bytes": len(payloads[canonical]),
                    "version": "course1000-e06-seed123-demo" if canonical == "weights/goggles.pt" else "course300-20261216",
                    "training_dataset": "course1000_v1_20261219" if canonical == "weights/goggles.pt" else "course300_20261216",
                }
                for component, canonical in (
                    ("face_detection", "weights/face.onnx"),
                    ("classifier", "weights/goggles.pt"),
                    ("reverse_exclusion", "weights/reverse.pt"),
                )
            ],
            "offline_evidence": {
                "archive_root": v.OFFLINE_ARCHIVE_REL,
                "checksums_path": v.OFFLINE_CHECKSUMS_REL,
                "loaded_as_active_weights": False,
                "rollback": {
                    "role": "rollback",
                    "component": "classifier",
                    "id": "goggles-reverse-v1",
                    "original_path": v.OFFLINE_ROLLBACK_ORIGINAL_PATH,
                    "archived_path": v.OFFLINE_ROLLBACK_ARCHIVED_PATH,
                    "sha256": rollback_sha,
                    "bytes": len(payloads["weights/goggles-yolo11n-cls-reverse-v1.pt"]),
                    "version": "f067beb27e23-reverse-v1",
                    "training_dataset": "unknown",
                },
                "previous_default_classifier": {
                    "role": "previous_default_rollback",
                    "component": "classifier",
                    "id": "goggles-course300-20261216",
                    "original_path": previous_legacy,
                    "archived_path": previous_archived,
                    "sha256": previous_default_sha,
                    "bytes": len(payloads[previous_legacy]),
                    "version": "course300-20261216",
                    "training_dataset": "course300_20261216",
                    "auto_load": False,
                },
                "notes": "fixture offline evidence",
            },
            "compatibility": {"single_demo_pipeline": True},
        }
        self.write("weights/manifest.json", json.dumps(manifest))
        specs = []
        for entry in manifest["weights"]:
            canonical = entry["path"]
            specs.append(
                {
                    "role": f"active_{Path(canonical).stem}",
                    "path": canonical,
                    "sha256": _sha(payloads[canonical]),
                    "release_record": (
                        v.DEMO_RELEASE_RECORD_REL
                        if canonical == "weights/goggles.pt"
                        else v.PRODUCTION_RECORD_REL
                    ),
                }
            )
        production_doc = " ".join(
            [
                _sha(payloads["weights/face.onnx"]),
                _sha(payloads["weights/reverse.pt"]),
                previous_default_sha,
            ]
        )
        self.write(v.PRODUCTION_RECORD_REL, production_doc)
        self.write(
            v.DEMO_RELEASE_RECORD_REL,
            f"demo selection {_sha(payloads['weights/goggles.pt'])} {previous_default_sha}",
        )
        self.write("docs/releases/production-2026-12-09.md", rollback_sha)
        return specs, manifest

    def test_release_weights_pass_and_sha_mismatch(self) -> None:
        specs, manifest = self._release_weights_fixture()
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(len(result["details"]["weights"]), 3)
        self.assertTrue(all(doc["exists"] for doc in result["details"]["release_documents"]))
        manifest_report = result["details"]["manifest"]
        self.assertTrue(manifest_report["ok"], manifest_report["issues"])
        self.assertEqual(manifest_report["schema_version"], 1)
        self.assertEqual(len(manifest_report["production"]), 3)
        self.assertEqual(len(manifest_report["legacy"]), 2)
        self.assertTrue(all(item["matches_expected"] for item in manifest_report["production"]))
        self.assertTrue(all(item["documented_in_manifest"] for item in manifest_report["legacy"]))
        self.assertTrue(all(not item["exists_in_weights"] for item in manifest_report["legacy"]))
        self.assertTrue(all(item["matches_expected"] for item in manifest_report["legacy"]))
        self.assertTrue(all(item["matches_standard"] for item in manifest_report["legacy"]))
        self.assertTrue(manifest_report["rollback"]["matches_expected"])
        weights_dir = result["details"]["weights_dir"]
        self.assertTrue(weights_dir["ok"], weights_dir)
        self.assertEqual(weights_dir["forbidden_present"], [])
        offline = result["details"]["offline_archive"]
        self.assertTrue(offline["ok"], offline["issues"])
        self.assertEqual(offline["details"]["archive_dir"], v.OFFLINE_ARCHIVE_REL)
        self.assertEqual(len(offline["details"]["entries"]), 6)
        self.assertTrue(all(item["matches_expected"] for item in offline["details"]["entries"]))

        # Tampered standard weight fails with a SHA mismatch.
        self.write("weights/goggles.pt", b"tampered")
        result = v.check_release_weights(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("weight_sha_mismatch" in issue for issue in result["issues"]))
        self.assertTrue(any("manifest_standard_weight_sha_mismatch" in issue for issue in result["issues"]))
        self.write("weights/goggles.pt", b"demo-cls-bytes")

        # Offline legacy alias/rollback files must not reappear in weights/.
        self.write("weights/yolov8n-face.onnx", b"face-bytes")
        result = v.check_release_weights(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("offline_weight_present_in_weights" in issue for issue in result["issues"]))
        self.assertTrue(any("weights_dir_unexpected_file" in issue for issue in result["issues"]))
        self.write("weights/goggles-yolo11n-cls-reverse-v1.pt", b"rollback-bytes")
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(any("offline_weight_present_in_weights: weights/goggles-yolo11n-cls-reverse-v1.pt" in issue for issue in result["issues"]))
        (self.root / "weights/yolov8n-face.onnx").unlink()
        (self.root / "weights/goggles-yolo11n-cls-reverse-v1.pt").unlink()

        # Any extra file/dir in weights/ fails the single-demo directory allowlist.
        self.write("weights/candidate.pt", b"candidate")
        result = v.check_release_weights(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("weights_dir_unexpected_file: weights/candidate.pt" in issue for issue in result["issues"]))
        (self.root / "weights/candidate.pt").unlink()

        # Missing manifest, invalid schema, active-field removal and manifest drift fail closed.
        (self.root / "weights/manifest.json").unlink()
        result = v.check_release_weights(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("weights_manifest_missing" in issue for issue in result["issues"]))
        bad_manifest = json.loads(json.dumps(manifest))
        bad_manifest["schema_version"] = 2
        self.write("weights/manifest.json", json.dumps(bad_manifest))
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(any("weights_manifest_schema_invalid" in issue for issue in result["issues"]))
        active_manifest = json.loads(json.dumps(manifest))
        active_manifest["candidates"] = []
        self.write("weights/manifest.json", json.dumps(active_manifest))
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(any("legacy active field present candidates" in issue for issue in result["issues"]))
        drifted = json.loads(json.dumps(manifest))
        drifted["weights"][1]["sha256"] = _sha(b"other-valid-bytes")
        self.write("weights/manifest.json", json.dumps(drifted))
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(any("weights_manifest_sha_mismatch[weights/goggles.pt]" in issue for issue in result["issues"]))
        self.write("weights/manifest.json", json.dumps(manifest))

        # Offline rollback evidence SHA drift is rejected without loading it as an active weight.
        rollback_drift = json.loads(json.dumps(manifest))
        rollback_drift["offline_evidence"]["rollback"]["sha256"] = _sha(b"other-valid-bytes")
        self.write("weights/manifest.json", json.dumps(rollback_drift))
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(any("weights_manifest_rollback_sha_mismatch" in issue for issue in result["issues"]))
        self.write("weights/manifest.json", json.dumps(manifest))

        # Offline archive checks: tampered archived file, missing checksums, unexpected file.
        archived = self.root / v.OFFLINE_ROLLBACK_ARCHIVED_PATH
        original_archived = archived.read_bytes()
        archived.write_bytes(b"X" * len(original_archived))
        result = v.check_release_weights(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("offline_archived_sha_mismatch" in issue for issue in result["issues"]))
        archived.write_bytes(original_archived)
        checksums_text = (self.root / v.OFFLINE_CHECKSUMS_REL).read_text(encoding="utf-8")
        (self.root / v.OFFLINE_CHECKSUMS_REL).unlink()
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(any("offline_checksums_missing" in issue for issue in result["issues"]))
        self.write(v.OFFLINE_CHECKSUMS_REL, checksums_text)
        self.write(f"{v.OFFLINE_ARCHIVE_REL}/unexpected.bin", b"unexpected")
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(any("offline_archive_unlisted_file" in issue for issue in result["issues"]))
        (self.root / f"{v.OFFLINE_ARCHIVE_REL}/unexpected.bin").unlink()

        # Missing release-record hash and missing active weight both fail.
        self.write("docs/releases/production-2026-12-16.md", "empty record")
        result = v.check_release_weights(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("release_record_missing_sha" in issue for issue in result["issues"]))
        self.write(
            "docs/releases/production-2026-12-16.md",
            " ".join(
                spec["sha256"] for spec in specs if spec["release_record"] == v.PRODUCTION_RECORD_REL
            )
            + " "
            + _sha(b"course300-cls-bytes"),
        )
        (self.root / "weights/reverse.pt").unlink()
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(any("weight_missing" in issue for issue in result["issues"]))
        self.assertTrue(any("manifest_standard_weight_missing" in issue for issue in result["issues"]))

    def test_offline_archive_absent_is_warning_and_missing_required_docs_fail(self) -> None:
        specs, _manifest = self._release_weights_fixture()
        (self.root / "weights/README.md").unlink()
        result = v.check_release_weights(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("weights_dir_missing_required: weights/README.md" in issue for issue in result["issues"]))
        self.write("weights/README.md", "# fixture weights\n")
        import shutil

        shutil.rmtree(self.root / v.OFFLINE_ARCHIVE_REL)
        result = v.check_release_weights(self.root, expected=specs)
        self.assertTrue(result["ok"], result["issues"])
        self.assertIn("offline_archive_absent", result["warnings"])

    # -- 2. explicit frozen metadata helper --------------------------------

    def test_frozen_metadata_sha_mismatch_and_missing(self) -> None:
        first = b"manifest-content"
        second = b"index-content"
        self.write("dataset/metadata/snapshots/course1000_manifest.json", first)
        self.write("dataset/metadata/snapshots/course1000_index.csv", second)
        specs = [
            {"name": "manifest", "path": "dataset/metadata/snapshots/course1000_manifest.json", "sha256": _sha(first)},
            {"name": "index", "path": "dataset/metadata/snapshots/course1000_index.csv", "sha256": _sha(second)},
        ]
        result = v.check_frozen_metadata(self.root, expected=specs)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["details"]["matched"], 2)

        self.write("dataset/metadata/snapshots/course1000_manifest.json", b"changed")
        result = v.check_frozen_metadata(self.root, expected=specs)
        self.assertFalse(result["ok"])
        self.assertTrue(any("frozen_sha_mismatch" in issue for issue in result["issues"]))

        (self.root / "dataset/metadata/snapshots/course1000_index.csv").unlink()
        result = v.check_frozen_metadata(self.root, expected=specs)
        self.assertTrue(any("frozen_file_missing" in issue for issue in result["issues"]))

    # -- new physical layout fixture ---------------------------------------

    def _video_retirement_versions(self, frozen_refs: dict) -> dict:
        manifest = f"{FIXTURE_ARCHIVE_ROOT}/MANIFEST.json"
        verify = f"{FIXTURE_ARCHIVE_ROOT}/ARCHIVE_VERIFY.json"
        return {
            "retired_at_beijing": "2026-12-19T20:10:24+08:00",
            "reason": "user_decided_remove_video_round10",
            "active_removed": True,
            "archive_root": FIXTURE_ARCHIVE_ROOT,
            "archive_manifest": manifest,
            "archive_manifest_sha256": _sha(FIXTURE_ARCHIVE_MANIFEST),
            "archive_verify": verify,
            "archive_verify_sha256": _sha(FIXTURE_ARCHIVE_VERIFY),
            "restore_doc": f"{FIXTURE_ARCHIVE_ROOT}/RESTORE.md",
            "counts": {"active_dataset_videos_files": 456, "active_dataset_videos_bytes": 1745653581},
            "legacy_frozen_snapshot_refs": frozen_refs,
            "archived_paths": {
                "dataset_videos": f"{FIXTURE_ARCHIVE_ROOT}/dataset/videos",
                "challenge_videos_cache": f"{FIXTURE_ARCHIVE_ROOT}/.cache/dataset_work/conversion/challenge_videos",
            },
            "schema_note": "fixture additive traceability record",
        }

    def _video_retirement_statistics(self) -> dict:
        return {
            "active": False,
            "retired_at_beijing": "2026-12-19T20:10:24+08:00",
            "reason": "user_decided_remove_video_round10",
            "active_path": "dataset/videos",
            "active_files": 456,
            "active_bytes": 1745653581,
            "archived_path": f"{FIXTURE_ARCHIVE_ROOT}/dataset/videos",
            "archive_root": FIXTURE_ARCHIVE_ROOT,
            "archive_manifest": f"{FIXTURE_ARCHIVE_ROOT}/MANIFEST.json",
            "archive_manifest_sha256": _sha(FIXTURE_ARCHIVE_MANIFEST),
            "archive_verify": f"{FIXTURE_ARCHIVE_ROOT}/ARCHIVE_VERIFY.json",
            "archive_verify_sha256": _sha(FIXTURE_ARCHIVE_VERIFY),
            "restore_doc": f"{FIXTURE_ARCHIVE_ROOT}/RESTORE.md",
            "challenge_videos_cache": {
                "original_path": ".cache/dataset_work/conversion/challenge_videos",
                "files": 13,
            },
            "frozen_snapshot_refs_preserved": [
                "dataset/metadata/versions/m5_realvideo/",
                "dataset/metadata/versions/m5b_30clip/",
            ],
        }

    def _video_retirement_checksums(self) -> dict:
        return {
            "retired_at_beijing": "2026-12-19T20:10:24+08:00",
            "reason": "user_decided_remove_video_round10",
            "active_removed": True,
            "archive_root": FIXTURE_ARCHIVE_ROOT,
            "archive_manifest": f"{FIXTURE_ARCHIVE_ROOT}/MANIFEST.json",
            "archive_manifest_sha256": _sha(FIXTURE_ARCHIVE_MANIFEST),
            "archive_verify": f"{FIXTURE_ARCHIVE_ROOT}/ARCHIVE_VERIFY.json",
            "archive_verify_sha256": _sha(FIXTURE_ARCHIVE_VERIFY),
            "restore_doc": f"{FIXTURE_ARCHIVE_ROOT}/RESTORE.md",
            "removed_from_active": {"prefix": "videos/", "files": 456, "bytes": 1745653581},
            "retired_cache": {
                "original_path": ".cache/dataset_work/conversion/challenge_videos",
                "files": 13,
            },
            "frozen_snapshot_refs_preserved": [
                "dataset/metadata/versions/m5_realvideo/",
                "dataset/metadata/versions/m5b_30clip/",
            ],
            "frozen_snapshot_files_preserved": {"versions_dir_total": 41, "compat_frozen_total": 8},
            "schema_note": "fixture checksums traceability",
        }

    def _new_layout_fixture(self, *, resolver_limit: int = 10) -> dict:
        """Create a synthetic target dataset tree with valid metadata/manifests."""
        dataset = self.root / "dataset"
        for directory in (
            "originals/images",
            "goggles/train/wearing",
            "goggles/train/not_wearing",
            "goggles/val/wearing",
            "goggles/val/not_wearing",
            "goggles/test/wearing",
            "goggles/test/not_wearing",
            "faces/images/train",
            "faces/images/val",
            "faces/images/test",
            "faces/labels/train",
            "faces/labels/val",
            "faces/labels/test",
            "challenge/non_human",
            "challenge/eyewear",
            "challenge/low_quality",
            "challenge/occlusion",
        ):
            directory_path = dataset / directory
            directory_path.mkdir(parents=True, exist_ok=True)
            (directory_path / "placeholder.bin").write_bytes(b"placeholder")
        self.write("dataset/README.md", "# Synthetic DS-REF-01 dataset\n")
        self.write("dataset/originals/sources.csv", "uid,source_url,license,credit\n")
        self.write("dataset/originals/licenses.json", json.dumps({"entries": []}))
        self.write(
            "dataset/faces/data.yaml",
            "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
            "names:\n  0: wearing_goggles\n  1: not_wearing_goggles\n",
        )
        # Frozen video snapshots are preserved under metadata/versions (traceability only).
        self.write("dataset/metadata/versions/m5_realvideo/clips_manifest.json", FIXTURE_FROZEN_REAL)
        self.write("dataset/metadata/versions/m5b_30clip/clips_manifest.json", FIXTURE_FROZEN_M5B)
        frozen_refs = {
            "m5_realvideo": {
                "snapshot_dir": "dataset/metadata/versions/m5_realvideo/",
                "files": {
                    "dataset/metadata/versions/m5_realvideo/clips_manifest.json": {
                        "sha256": _sha(FIXTURE_FROZEN_REAL),
                        "bytes": len(FIXTURE_FROZEN_REAL),
                    }
                },
                "preserved_byte_identical": True,
            },
            "m5b_30clip": {
                "snapshot_dir": "dataset/metadata/versions/m5b_30clip/",
                "files": {
                    "dataset/metadata/versions/m5b_30clip/clips_manifest.json": {
                        "sha256": _sha(FIXTURE_FROZEN_M5B),
                        "bytes": len(FIXTURE_FROZEN_M5B),
                    }
                },
                "preserved_byte_identical": True,
            },
        }
        statistics = {
            "course1000": {"total": 1000},
            "target_tree": {
                "root_entries": ["README.md", "originals", "goggles", "faces", "challenge", "metadata"],
                "planned_ops_by_category": {"originals": 1, "metadata": 1},
                "planned_ops_by_top_dir": {"README.md": 1},
            },
            "retired_videos": self._video_retirement_statistics(),
        }
        self.write("dataset/metadata/statistics.json", json.dumps(statistics))
        self.write("dataset/metadata/exclusions.csv", "uid,reason\n")
        self.write(
            "dataset/metadata/versions.json",
            json.dumps(
                {
                    "schema_version": "dataset_versions_v1",
                    "path_conventions": {
                        "business_directories": ["originals", "goggles", "faces", "challenge", "metadata"],
                    },
                    "active": {
                        "course1000": "course1000_v1_20261219",
                        "challenge200": "challenge200_m2_20261219",
                    },
                    "editions": {
                        "course1000_v1_20261219": {"split": "goggles"},
                        "challenge200_m2_20261219": {"split": "challenge"},
                    },
                    "video_retirement": self._video_retirement_versions(frozen_refs),
                }
            ),
        )

        # Synthetic goggles manifest: 1000 rows, 450/550, 700/150/150, 922 groups, 0 cross-split.
        split_specs = [
            ("train", "wearing", 323),
            ("train", "not_wearing", 377),
            ("val", "wearing", 61),
            ("val", "not_wearing", 89),
            ("test", "wearing", 66),
            ("test", "not_wearing", 84),
        ]
        # Group counts: train 646 (54 duplicated), val 138 (12 duplicated), test 138 (12 duplicated).
        group_duplicates = {"train": 54, "val": 12, "test": 12}
        split_rows = {"train": 700, "val": 150, "test": 150}
        group_needed = {split: count - group_duplicates[split] for split, count in split_rows.items()}
        split_row_index = {"train": 0, "val": 0, "test": 0}
        goggles_rows = []
        row_index = 0
        for split, label, count in split_specs:
            for _ in range(count):
                local_index = split_row_index[split]
                group_index = local_index if local_index < group_needed[split] else local_index - group_needed[split]
                group = f"{split}_group_{group_index:04d}"
                split_row_index[split] += 1
                relative = f"dataset/goggles/{split}/{label}/img_{row_index:04d}.jpg"
                goggles_rows.append(
                    {
                        "uid": f"g{row_index:04d}",
                        "key": f"key:g{row_index:04d}",
                        "display_path": relative,
                        "display_sha256_expected": "0" * 64,
                        "display_bytes_expected": "0",
                        "split": split,
                        "label": label,
                        "group": group,
                        "group_key": group,
                    }
                )
                row_index += 1
        goggles_sample_indices = set(v._select_indices(len(goggles_rows), resolver_limit))
        for position in goggles_sample_indices:
            payload = f"goggles-{position:04d}".encode("utf-8")
            target = self.write(goggles_rows[position]["display_path"], payload)
            goggles_rows[position]["display_sha256_expected"] = _sha(payload)
            goggles_rows[position]["display_bytes_expected"] = str(len(payload))
        # Keep SHA values valid even for unsampled rows (paths need not exist when sampling).
        for position, row in enumerate(goggles_rows):
            if position not in goggles_sample_indices:
                payload = f"goggles-{position:04d}".encode("utf-8")
                row["display_sha256_expected"] = _sha(payload)
                row["display_bytes_expected"] = str(len(payload))
        goggles_path = self.write(
            "dataset/goggles/manifest.csv",
            self._csv_text(
                [
                    "uid",
                    "key",
                    "split",
                    "label",
                    "group",
                    "group_key",
                    "display_path",
                    "display_sha256_expected",
                    "display_bytes_expected",
                ],
                goggles_rows,
            ),
        )
        self.write(
            "dataset/goggles/groups.json",
            json.dumps(
                {
                    "summary": {
                        "total_records": 1000,
                        "total_groups": 922,
                        "cross_split_groups": 0,
                    },
                    "groups": {},
                }
            ),
        )

        # Synthetic challenge manifest: 200 challenge + 1 fixed regression.
        challenge_rows = []
        challenge_specs = [
            ("dev", "unable_to_determine", 65),
            ("dev", "not_wearing", 45),
            ("dev", "wearing", 10),
            ("holdout", "unable_to_determine", 50),
            ("holdout", "not_wearing", 25),
            ("holdout", "wearing", 5),
        ]
        challenge_index = 0
        for split, label, count in challenge_specs:
            for _ in range(count):
                relative = f"dataset/challenge/non_human/challenge_{challenge_index:04d}.png"
                challenge_rows.append(
                    {
                        "uid": f"ch{challenge_index:04d}",
                        "role": "challenge",
                        "container_path": relative,
                        "sha256": "0" * 64,
                        "bytes": "0",
                        "split": split,
                        "expected_label": label,
                        "challenge_category": "cartoon_game",
                        "group": f"ch_group_{challenge_index:04d}",
                    }
                )
                challenge_index += 1
        challenge_rows.append(
            {
                "uid": "M2-FIXED-SUNFLOWER-01",
                "role": "fixed_regression",
                "container_path": "dataset/challenge/non_human/fixed_sunflower.png",
                "sha256": "0" * 64,
                "bytes": "0",
                "split": "not_applicable_fixed_regression",
                "expected_label": "unable_to_determine",
                "challenge_category": "fixed_regression_sunflower",
                "group": "fixed_regression_sunflower_substitute",
            }
        )
        challenge_sample_indices = set(v._select_indices(len(challenge_rows), resolver_limit))
        for position, row in enumerate(challenge_rows):
            payload = f"challenge-{position:04d}".encode("utf-8")
            if position in challenge_sample_indices:
                self.write(row["container_path"], payload)
            row["sha256"] = _sha(payload)
            row["bytes"] = str(len(payload))
        self.write(
            "dataset/challenge/manifest.csv",
            self._csv_text(
                [
                    "uid",
                    "role",
                    "container_path",
                    "sha256",
                    "bytes",
                    "split",
                    "expected_label",
                    "challenge_category",
                    "group",
                ],
                challenge_rows,
            ),
        )

        # Self-verifying checksums metadata for key files.
        checksum_paths = [
            "metadata/versions.json",
            "metadata/statistics.json",
            "metadata/exclusions.csv",
            "goggles/manifest.csv",
            "goggles/groups.json",
            "challenge/manifest.csv",
            "faces/data.yaml",
            "README.md",
        ]
        self.write(
            "dataset/metadata/checksums.json",
            json.dumps(
                {
                    "schema_version": "dataset_checksums_v1",
                    "algorithm": "sha256",
                    "video_retirement": self._video_retirement_checksums(),
                    "files": {relative: _sha_file(dataset / relative) for relative in checksum_paths},
                }
            ),
        )
        return {
            "goggles_rows": goggles_rows,
            "challenge_rows": challenge_rows,
            "goggles_path": goggles_path,
        }

    @staticmethod
    def _csv_text(fieldnames: list[str], rows: list[dict[str, str]]) -> str:
        import io

        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return output.getvalue()

    def test_new_layout_structure_metadata_and_manifest_checks_pass(self) -> None:
        self._new_layout_fixture(resolver_limit=10)
        structure = v.verify_physical_structure(self.root)
        self.assertTrue(structure["ok"], structure["issues"])
        self.assertEqual(structure["details"]["max_directory_depth"], 3)
        metadata = v.verify_new_metadata(self.root)
        self.assertTrue(metadata["ok"], metadata["issues"])
        self.assertGreaterEqual(metadata["details"]["checksum_verified"], 8)
        goggles = v.verify_goggles_manifest(self.root, resolver_limit=10)
        self.assertTrue(goggles["ok"], goggles["issues"])
        self.assertEqual(goggles["details"]["groups_count"], 922)
        self.assertEqual(goggles["details"]["cross_split_group_count"], 0)
        challenge = v.verify_challenge_manifest(self.root, resolver_limit=10)
        self.assertTrue(challenge["ok"], challenge["issues"])
        self.assertEqual(challenge["details"]["challenge_count"], 200)
        self.assertEqual(challenge["details"]["fixed_regression_count"], 1)

    def test_new_layout_rejects_legacy_hidden_empty_depth_and_missing_entries(self) -> None:
        self._new_layout_fixture(resolver_limit=5)
        # Extra legacy root tree.
        self.write("dataset/raw/old.jpg", b"old")
        result = v.verify_physical_structure(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("unexpected_root_entry: raw" in issue for issue in result["issues"]))
        (self.root / "dataset/raw/old.jpg").unlink()
        (self.root / "dataset/raw").rmdir()

        # Hidden entry.
        self.write("dataset/metadata/.hidden.tmp", b"x")
        result = v.verify_physical_structure(self.root)
        self.assertTrue(any("hidden_entry_in_new_structure" in issue for issue in result["issues"]))
        (self.root / "dataset/metadata/.hidden.tmp").unlink()

        # Empty directory and over-depth directory.
        (self.root / "dataset/challenge/eyewear/empty_dir").mkdir()
        deep = self.root / "dataset/metadata/a/b/c"
        deep.mkdir(parents=True)
        result = v.verify_physical_structure(self.root)
        self.assertTrue(any("empty_directory_in_new_structure" in issue for issue in result["issues"]))
        self.assertTrue(any("directory_depth_exceeded" in issue for issue in result["issues"]))

    def test_new_metadata_rejects_checksum_tamper_legacy_paths_and_missing_files(self) -> None:
        self._new_layout_fixture(resolver_limit=5)
        # Tamper a file covered by checksums.json.
        self.write("dataset/README.md", "changed\n")
        result = v.verify_new_metadata(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("checksum_sha_mismatch" in issue for issue in result["issues"]))

        # Checksum entry pointing at a legacy tree must fail as unsafe.
        self.write(
            "dataset/metadata/checksums.json",
            json.dumps({"files": {"dataset/processed/course1000/manifest.json": "0" * 64}}),
        )
        result = v.verify_new_metadata(self.root)
        self.assertTrue(any("checksum_path_unsafe" in issue for issue in result["issues"]))

        # Missing checked file and invalid versions schema.
        self.write(
            "dataset/metadata/checksums.json",
            json.dumps({"files": {"metadata/versions.json": "0" * 64}}),
        )
        self.write("dataset/metadata/versions.json", json.dumps({"active": {}}))
        result = v.verify_new_metadata(self.root)
        self.assertTrue(any("versions_schema_missing" in issue for issue in result["issues"]))
        self.assertTrue(any("checksum_sha_mismatch" in issue for issue in result["issues"]) or any("checksum_file_missing" in issue for issue in result["issues"]))
        (self.root / "dataset/metadata/versions.json").unlink()
        result = v.verify_new_metadata(self.root)
        self.assertTrue(any("new_metadata_file_missing: metadata/versions.json" in issue for issue in result["issues"]))

    def test_new_manifest_checks_reject_tamper_legacy_paths_and_bad_counts(self) -> None:
        fixture = self._new_layout_fixture(resolver_limit=10)
        # Tamper a sampled file -> size/sha mismatch.
        first_path = self.root / fixture["goggles_rows"][0]["display_path"]
        original = first_path.read_bytes()
        first_path.write_bytes(original + b"x")
        result = v.verify_goggles_manifest(self.root, resolver_limit=10)
        self.assertFalse(result["ok"])
        self.assertTrue(any("size_mismatch" in issue for issue in result["issues"]))
        self.assertTrue(any("sha_mismatch" in issue for issue in result["issues"]))
        first_path.write_bytes(original)

        # Legacy manifest path must be rejected.
        rows = fixture["goggles_rows"]
        rows[0]["display_path"] = "dataset/processed/course1000_v1_20261219/" + Path(rows[0]["display_path"]).name
        self.write("dataset/goggles/manifest.csv", self._csv_text(list(rows[0].keys()), rows))
        result = v.verify_goggles_manifest(self.root, resolver_limit=10)
        self.assertFalse(result["ok"])
        self.assertTrue(any("path_resolution_failed" in issue for issue in result["issues"]))
        self.assertIn("Legacy/archive/cache path is forbidden", json.dumps(result["details"], ensure_ascii=False) + json.dumps(result["issues"], ensure_ascii=False))

        # Missing sampled path and bad count.
        rows[0]["display_path"] = "dataset/goggles/train/wearing/missing.jpg"
        self.write("dataset/goggles/manifest.csv", self._csv_text(list(rows[0].keys()), rows[:-1]))
        result = v.verify_goggles_manifest(self.root, resolver_limit=10)
        self.assertFalse(result["ok"])
        self.assertTrue(any("goggles_record_count_mismatch" in issue for issue in result["issues"]))
        self.assertTrue(any("manifest_path_missing" in issue or "path_resolution_failed" in issue for issue in result["issues"]))

        # Challenge fixed regression row removal must be detected.
        challenge_rows = fixture["challenge_rows"]
        self.write(
            "dataset/challenge/manifest.csv",
            self._csv_text(list(challenge_rows[0].keys()), challenge_rows[:-1]),
        )
        result = v.verify_challenge_manifest(self.root, resolver_limit=10)
        self.assertFalse(result["ok"])
        self.assertTrue(any("challenge_fixed_regression_count_mismatch" in issue for issue in result["issues"]))
        self.assertTrue(any("challenge_record_count_mismatch" in issue for issue in result["issues"]))

    def test_new_metadata_target_files_schema_and_draft_finalization(self) -> None:
        self._new_layout_fixture(resolver_limit=5)
        dataset = self.root / "dataset"
        target_paths = [
            "dataset/README.md",
            "dataset/metadata/versions.json",
            "dataset/metadata/statistics.json",
            "dataset/metadata/exclusions.csv",
            "dataset/goggles/manifest.csv",
            "dataset/goggles/groups.json",
            "dataset/challenge/manifest.csv",
            "dataset/faces/data.yaml",
        ]
        target_files = []
        for rel in target_paths:
            target_files.append(
                {
                    "target_path": rel,
                    "required": True,
                    "status": "generated_verified",
                    "sha256": _sha_file(self.root / rel),
                    "bytes": (self.root / rel).stat().st_size,
                }
            )
        target_files.append(
            {
                "target_path": "dataset/metadata/checksums.json",
                "required": True,
                "status": "self_reference_excluded",
                "sha256": None,
                "bytes": None,
            }
        )
        final_checksums = {
            "schema": "ds_ref01_dataset_checksums_v1",
            "draft": False,
            "status": "final",
            "hash_algorithm": "SHA-256",
            "video_retirement": self._video_retirement_checksums(),
            "target_files": target_files,
        }
        self.write("dataset/metadata/checksums.json", json.dumps(final_checksums))
        result = v.verify_new_metadata(self.root)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["details"]["checksum_verified"], len(target_paths))

        # A pending required target must not pass silently.
        pending = json.loads(json.dumps(final_checksums))
        pending["target_files"][0]["sha256"] = None
        pending["target_files"][0]["status"] = "pending_target_generation"
        self.write("dataset/metadata/checksums.json", json.dumps(pending))
        result = v.verify_new_metadata(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("checksums_target_sha_missing_or_pending" in issue for issue in result["issues"]))
        self.assertTrue(any("checksums_target_status_not_verified" in issue for issue in result["issues"]))

        # Draft metadata must be finalized after switch.
        pending["draft"] = True
        pending["status"] = "draft_pending_switch"
        self.write("dataset/metadata/checksums.json", json.dumps(pending))
        result = v.verify_new_metadata(self.root)
        self.assertTrue(any("checksums_is_draft_not_final" in issue for issue in result["issues"]))
        self.assertTrue(any("checksums_status_not_final" in issue for issue in result["issues"]))

    def test_new_metadata_switcher_files_checksum_schema(self) -> None:
        self._new_layout_fixture(resolver_limit=5)
        checksum_paths = [
            "README.md",
            "metadata/versions.json",
            "metadata/statistics.json",
            "metadata/exclusions.csv",
            "goggles/manifest.csv",
            "goggles/groups.json",
            "challenge/manifest.csv",
            "faces/data.yaml",
        ]
        payload = {
            "schema": "dataset_checksums_v1",
            "generated_at_beijing": "2026-12-19T13:00:00+08:00",
            "path_base": "project_root",
            "algorithm": "sha256",
            "video_retirement": self._video_retirement_checksums(),
            "counts": {"files": len(checksum_paths), "bytes": 0},
            "files": {
                rel: {
                    "sha256": _sha_file(self.root / "dataset" / rel),
                    "bytes": (self.root / "dataset" / rel).stat().st_size,
                    "mode": "generate",
                }
                for rel in checksum_paths
            },
        }
        self.write("dataset/metadata/checksums.json", json.dumps(payload))
        result = v.verify_new_metadata(self.root)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["details"]["checksum_entries"], len(checksum_paths))
        self.assertEqual(result["details"]["checksum_verified"], len(checksum_paths))

    def test_retired_videos_active_scanner_and_metadata_reject_regressions(self) -> None:
        import shutil

        self._new_layout_fixture(resolver_limit=5)
        baseline = v.verify_new_metadata(self.root)
        self.assertTrue(baseline["ok"], baseline["issues"])
        retirement = baseline["details"]["video_retirement"]
        self.assertTrue(retirement["ok"], retirement)
        self.assertFalse(retirement["archive_present"])
        self.assertEqual(retirement["frozen_snapshot_files_verified"], 2)

        # Active dataset/videos must be rejected by both structure and metadata checks.
        self.write("dataset/videos/annotations.json", json.dumps({"clips": []}))
        structure = v.verify_physical_structure(self.root)
        self.assertFalse(structure["ok"])
        self.assertTrue(any("retired_videos_still_active" in issue for issue in structure["issues"]))
        self.assertTrue(any("unexpected_root_entry: videos" in issue for issue in structure["issues"]))
        metadata = v.verify_new_metadata(self.root)
        self.assertFalse(metadata["ok"])
        self.assertTrue(any("retired_videos_still_active: dataset/videos" in issue for issue in metadata["issues"]))
        shutil.rmtree(self.root / "dataset/videos")

        # README listing the retired active root entry fails.
        readme_path = self.root / "dataset/README.md"
        readme_text = readme_path.read_text(encoding="utf-8")
        self.write("dataset/README.md", "originals/goggles/faces/challenge/videos/metadata\n")
        result = v.verify_new_metadata(self.root)
        self.assertTrue(any("dataset_readme_lists_retired_videos_active" in issue for issue in result["issues"]))
        readme_path.write_text(readme_text, encoding="utf-8")

        # versions.json active entries must not list videos; video_retirement must exist.
        versions_path = self.root / "dataset/metadata/versions.json"
        versions_text = versions_path.read_text(encoding="utf-8")
        cases = []
        versions = json.loads(versions_text)
        versions["path_conventions"]["business_directories"].append("videos")
        cases.append(("versions_business_directories_include_retired_videos", versions))
        versions = json.loads(versions_text)
        versions["active_versions"] = {"m5_realvideo": {"status": "finalized_online"}}
        cases.append(("versions_active_versions_include_retired_video_pack", versions))
        versions = json.loads(versions_text)
        versions["derived_records"] = {"video_annotations": "dataset/videos/annotations.json"}
        cases.append(("versions_derived_records_reference_retired_videos", versions))
        versions = json.loads(versions_text)
        versions.pop("video_retirement")
        cases.append(("versions_video_retirement_missing", versions))
        for needle, payload in cases:
            self.write("dataset/metadata/versions.json", json.dumps(payload))
            result = v.verify_new_metadata(self.root)
            self.assertFalse(result["ok"], needle)
            self.assertTrue(any(needle in issue for issue in result["issues"]), result["issues"])
        versions_path.write_text(versions_text, encoding="utf-8")

        # statistics.json must not list active videos; retired_videos declaration must stay valid.
        stats_path = self.root / "dataset/metadata/statistics.json"
        stats_text = stats_path.read_text(encoding="utf-8")
        cases = []
        stats = json.loads(stats_text)
        stats["target_tree"]["root_entries"].append("videos")
        cases.append(("statistics_root_entries_include_retired_videos", stats))
        stats = json.loads(stats_text)
        stats["target_tree"]["planned_ops_by_category"]["videos"] = 456
        cases.append(("statistics_planned_ops_by_category_include_retired_videos", stats))
        stats = json.loads(stats_text)
        stats["videos"] = {"clips_total": 60}
        cases.append(("statistics_active_videos_section_present", stats))
        stats = json.loads(stats_text)
        stats["retired_videos"]["active"] = True
        cases.append(("statistics_retired_videos_invalid: active must be false", stats))
        stats = json.loads(stats_text)
        stats.pop("retired_videos")
        cases.append(("statistics_retired_videos_missing", stats))
        for needle, payload in cases:
            self.write("dataset/metadata/statistics.json", json.dumps(payload))
            result = v.verify_new_metadata(self.root)
            self.assertFalse(result["ok"], needle)
            self.assertTrue(any(needle in issue for issue in result["issues"]), result["issues"])
        stats_path.write_text(stats_text, encoding="utf-8")

        # checksums.json must not contain videos entries/tree digest and keeps declaration.
        checksums_path = self.root / "dataset/metadata/checksums.json"
        checksums_text = checksums_path.read_text(encoding="utf-8")
        cases = []
        checksums = json.loads(checksums_text)
        checksums["files"]["videos/annotations.json"] = {"sha256": "0" * 64, "bytes": 0, "mode": "hardlink"}
        cases.append(("checksums_retired_videos_entry_present", checksums))
        checksums = json.loads(checksums_text)
        checksums["tree_digests"] = {"videos": {"files": 456, "bytes": 1, "manifest_sha256": "0" * 64}}
        cases.append(("checksums_tree_digests_include_retired_videos", checksums))
        checksums = json.loads(checksums_text)
        checksums.pop("video_retirement")
        cases.append(("checksums_video_retirement_missing", checksums))
        checksums = json.loads(checksums_text)
        checksums["counts"] = {"files": 999, "bytes": 0}
        cases.append(("checksums_counts_files_mismatch", checksums))
        for needle, payload in cases:
            self.write("dataset/metadata/checksums.json", json.dumps(payload))
            result = v.verify_new_metadata(self.root)
            self.assertFalse(result["ok"], needle)
            self.assertTrue(any(needle in issue for issue in result["issues"]), result["issues"])
        checksums_path.write_text(checksums_text, encoding="utf-8")

        # Active retired video cache must be absent.
        cache_dir = self.root / ".cache/dataset_work/conversion/challenge_videos"
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "leftover.bin").write_bytes(b"leftover")
        result = v.verify_new_metadata(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("retired_videos_cache_still_active" in issue for issue in result["issues"]))
        shutil.rmtree(cache_dir)

        # Preserved frozen video snapshots are still verified byte-for-byte.
        frozen_path = self.root / "dataset/metadata/versions/m5_realvideo/clips_manifest.json"
        frozen_path.write_bytes(b"tampered-frozen")
        result = v.verify_new_metadata(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("frozen_video_snapshot_sha_mismatch" in issue for issue in result["issues"]))
        frozen_path.unlink()
        result = v.verify_new_metadata(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("frozen_video_snapshot_missing" in issue for issue in result["issues"]))
        frozen_path.write_bytes(FIXTURE_FROZEN_REAL)
        self.assertTrue(v.verify_new_metadata(self.root)["ok"])

    def test_retired_video_archive_manifest_verified_when_present(self) -> None:
        self._new_layout_fixture(resolver_limit=5)
        archive_root = self.root / FIXTURE_ARCHIVE_ROOT
        archive_root.mkdir(parents=True, exist_ok=True)
        result = v.verify_new_metadata(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("video_retirement_archive_manifest_missing" in issue for issue in result["issues"]))

        self.write(f"{FIXTURE_ARCHIVE_ROOT}/MANIFEST.json", FIXTURE_ARCHIVE_MANIFEST)
        self.write(f"{FIXTURE_ARCHIVE_ROOT}/ARCHIVE_VERIFY.json", FIXTURE_ARCHIVE_VERIFY)
        self.write(f"{FIXTURE_ARCHIVE_ROOT}/RESTORE.md", "# fixture restore\n")
        result = v.verify_new_metadata(self.root)
        self.assertTrue(result["ok"], result["issues"])
        retirement = result["details"]["video_retirement"]
        self.assertTrue(retirement["archive_present"])
        self.assertTrue(retirement["archive_manifest_verified"])
        self.assertEqual(retirement["archive_manifest"], f"{FIXTURE_ARCHIVE_ROOT}/MANIFEST.json")

        self.write(f"{FIXTURE_ARCHIVE_ROOT}/MANIFEST.json", b'{"schema":"tampered"}')
        result = v.verify_new_metadata(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("video_retirement_archive_manifest_sha_mismatch" in issue for issue in result["issues"]))
        self.write(f"{FIXTURE_ARCHIVE_ROOT}/MANIFEST.json", FIXTURE_ARCHIVE_MANIFEST)

        self.write(f"{FIXTURE_ARCHIVE_ROOT}/ARCHIVE_VERIFY.json", b'{"verified":false}')
        result = v.verify_new_metadata(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("video_retirement_archive_verify_sha_mismatch" in issue for issue in result["issues"]))

    # -- legacy path_map helpers (reproduction compatibility) --------------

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

    # -- 4. E06 seed123 demo-selected candidate -----------------------------

    def test_m4_candidate_selected_as_active_demo_weight(self) -> None:
        payload = b"candidate-weight-bytes"
        self.write("results/course1000_e06_seed123/formal/weights/best.pt", payload)
        self.write("weights/goggles.pt", payload)
        self.write("weights/.gitkeep", b"")
        candidate_sha = _sha(payload)
        result = v.check_m4_candidate(self.root, candidate_sha=candidate_sha)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["details"]["weights_files_scanned"], 2)
        self.assertEqual(
            result["details"]["candidate_sha_found_in_weights"],
            [{"path": "weights/goggles.pt", "sha256": candidate_sha}],
        )
        self.assertTrue(result["details"]["active_match"])

        # Missing / stale active classifier fails closed (no silent fallback to course300).
        self.write("weights/goggles.pt", b"stale-course300-bytes")
        result = v.check_m4_candidate(self.root, candidate_sha=candidate_sha)
        self.assertFalse(result["ok"])
        self.assertTrue(any("m4_candidate_not_active_demo_weight" in issue for issue in result["issues"]))
        self.write("weights/goggles.pt", payload)

        # A duplicate candidate copy in weights/ is rejected (single demo asset only).
        self.write("weights/copied-best.pt", payload)
        result = v.check_m4_candidate(self.root, candidate_sha=candidate_sha)
        self.assertFalse(result["ok"])
        self.assertTrue(any("m4_candidate_duplicate_in_weights" in issue for issue in result["issues"]))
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

        tracked = [
            ".gitignore",
            "weights/.gitkeep",
            "weights/manifest.json",
            "weights/README.md",
            "results/.gitkeep",
            "docs/data_sources/README.md",
        ]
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
            if filename == "e07_augment_r5.yaml":
                text = (
                    "name: course1000_r5_e07_augment_v1_s42\n"
                    "stage: E07\n"
                    "experiment_id: E07\n"
                    "seed: 42\n"
                )
            else:
                stage = "E" + stem.split("_", 1)[0][1:]
                name = "course1000_" + stem
                text = f"name: {name}\nstage: {stage}\n"
                if stage == "E06":
                    seed = int(stem.rsplit("seed", 1)[1])
                    text += f"seed: {seed}\n"
            self.write(f"configs/experiments/course1000/{filename}", text)

    def test_missing_config_and_explicit_name_validation(self) -> None:
        self.write_valid_configs()
        result = v.check_configs(self.root)
        self.assertTrue(result["ok"], result["issues"])

        # Missing required config fails.
        (self.root / "configs/experiments/course1000/e03_tight_crop.yaml").unlink()
        result = v.check_configs(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("required_config_missing" in issue for issue in result["issues"]))

        # Experimental names must be explicit: auto/debug is rejected.
        self.write_valid_configs()
        self.write("configs/experiments/course1000/e01_baseline.yaml", "name: auto\nstage: E01\n")
        result = v.check_configs(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("auto_or_debug" in issue for issue in result["issues"]))

        # Base/local config auto names are rejected too.
        self.write_valid_configs()
        self.write("configs/local.example.yaml", "train:\n  name: auto\n")
        result = v.check_configs(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("local.example.yaml.train.name" in issue for issue in result["issues"]))

        # Duplicate experiment name is rejected.
        self.write_valid_configs()
        self.write("configs/experiments/course1000/e02_augment.yaml", "name: course1000_e01_baseline\nstage: E02\n")
        result = v.check_configs(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("config_name_duplicate" in issue for issue in result["issues"]))

        # E08 config must not be selected.
        self.write_valid_configs()
        self.write(
            "configs/experiments/course1000/e08_crop_hold.yaml",
            "name: course1000_e08_crop_hold\nstage: E08\n",
        )
        result = v.check_configs(self.root)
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

    def test_active_e07_config_and_e08_not_selected(self) -> None:
        self.write_valid_configs()
        result = v.check_configs(self.root)
        self.assertTrue(result["ok"], result["issues"])
        self.assertFalse(result["details"]["e08_selected"])
        self.assertEqual(result["details"]["r5_checks"]["active_e07"]["name"], "course1000_r5_e07_augment_v1_s42")
        self.assertFalse(result["details"]["r5_checks"]["e08_selected"])

        # E07 seed suffix mismatch fails.
        self.write(
            "configs/experiments/course1000/e07_augment_r5.yaml",
            "name: course1000_r5_e07_augment_v1_s42\nstage: E07\nexperiment_id: E07\nseed: 123\n",
        )
        result = v.check_configs(self.root)
        self.assertFalse(result["ok"])
        self.assertTrue(any("r5_config_seed_suffix_mismatch" in issue for issue in result["issues"]))

    # -- 7. dry-run / output guard ----------------------------------------

    def test_output_guard_and_dry_run_no_writes(self) -> None:
        self.write_valid_configs()
        manifest, written = v.generate_and_maybe_write(
            self.root,
            output_dir=None,
            skip_git=True,
            skip_resolver=True,
            check_release_docs=False,
        )
        self.assertEqual(written, [])
        self.assertEqual(manifest["schema"], v.SCHEMA_VERSION)
        self.assertFalse(any(self.root.rglob("asset_version_manifest.json")))
        self.assertFalse(any(self.root.rglob("asset_version_report.md")))

        allowed = v.resolve_output_dir(self.root, v.DEFAULT_OUTPUT_DIR_REL)
        self.assertTrue(str(allowed).replace("\\", "/").endswith(v.DEFAULT_OUTPUT_DIR_REL))
        self.assertTrue(v.DEFAULT_OUTPUT_DIR_REL.startswith(".cache/dataset_work/validation/"))
        external = self.base / "external-report"
        self.assertEqual(v.resolve_output_dir(self.root, external), external.resolve())
        for bad in (
            "dataset/other",
            "dataset/interim/old/dir",
            "docs/out",
            "weights",
            "results/out",
            "scripts/out",
            ".cache/other",
            ".archive/out",
        ):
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
        report_text = (external / "asset_version_report.md").read_text(encoding="utf-8")
        self.assertIn("Round5 R5-08", report_text)
        self.assertIn("新物理目录布局与元数据", report_text)
        self.assertNotIn("dataset/interim/codebuddy1/round5/R5_08_engineering", report_text)
        self.assertNotIn("R5_05_06_training", report_text)


if __name__ == "__main__":
    unittest.main()
