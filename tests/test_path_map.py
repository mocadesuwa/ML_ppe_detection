"""Unit tests for the read-only R5 dataset path-map resolver in src.common."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import common


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ResolveDataPathTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.map_path = self.root / "dataset" / "path_map.v1.json"
        self.map_path.parent.mkdir(parents=True)
        self.patch_root = patch.object(common, "ROOT", self.root)
        self.patch_map = patch.object(common, "PATH_MAP_PATH", self.map_path)
        self.patch_root.start()
        self.patch_map.start()
        self.addCleanup(self.patch_root.stop)
        self.addCleanup(self.patch_map.stop)
        common.clear_path_map_cache()
        self.addCleanup(common.clear_path_map_cache)

    def write(self, relative: str, content: bytes = b"payload") -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def write_map(self, entries: list[dict], prefix_maps: list[dict] | None = None, *, extra: dict | None = None) -> None:
        payload = {
            "schema_version": "dataset_path_map_v1",
            "status": "applied",
            "dry_run": False,
            "not_applied": False,
            "generated_at_beijing": "2026-12-19T12:00:00+08:00",
            "editions": {},
            "entries": entries,
            "prefix_maps": prefix_maps or [],
        }
        if extra:
            payload.update(extra)
        self.map_path.write_text(json.dumps(payload), encoding="utf-8")

    def test_fallback_without_map_keeps_project_path(self) -> None:
        file_path = self.write("dataset/raw/a.jpg")
        self.assertEqual(common.resolve_data_path("dataset/raw/a.jpg"), file_path)
        self.assertEqual(common.resolve_data_path(str(file_path)), file_path)
        self.assertEqual(common.resolve_data_path("dataset/raw/a.jpg", verify_sha256=_sha(file_path)), file_path)

    def test_exact_move_and_legacy_alias_resolve_to_stable(self) -> None:
        stable = self.write("dataset/raw/originals/abc.jpg")
        alias = self.write("dataset/interim/codebuddy1/work/new_images/abc.jpg")
        self.write_map([{
            "id": "u1",
            "edition": "course1000_v1_20261219",
            "role": "raw_original",
            "sha256": _sha(stable),
            "bytes": stable.stat().st_size,
            "media_type": "image/jpeg",
            "source_path": ".cache/course300/abc.jpg",
            "stable_path": "dataset/raw/originals/abc.jpg",
            "archive_path": None,
            "action": "move",
            "legacy_paths": [
                ".cache/course300/abc.jpg",
                "dataset/interim/codebuddy1/work/new_images/abc.jpg",
            ],
        }])
        self.assertEqual(common.resolve_data_path(".cache/course300/abc.jpg"), stable)
        self.assertEqual(common.resolve_data_path(alias), stable)
        self.assertEqual(
            common.resolve_data_path("dataset/interim/codebuddy1/work/new_images/abc.jpg", verify_sha256=_sha(stable)),
            stable,
        )

    def test_planned_map_falls_back_to_source_when_stable_missing(self) -> None:
        source = self.write("dataset/interim/codebuddy1/train/x.jpg")
        self.write_map([{
            "id": "u2",
            "edition": "course1000_v1_20261219",
            "role": "raw_original",
            "sha256": _sha(source),
            "bytes": source.stat().st_size,
            "media_type": "image/jpeg",
            "source_path": "dataset/interim/codebuddy1/train/x.jpg",
            "stable_path": "dataset/raw/originals/" + _sha(source) + ".jpg",
            "archive_path": None,
            "action": "move",
            "legacy_paths": [],
        }])
        self.assertEqual(common.resolve_data_path("dataset/interim/codebuddy1/train/x.jpg"), source)

    def test_archive_entry_prefers_stable_then_archive_then_source(self) -> None:
        source = self.write("dataset/interim/work/a.json")
        archived = self.write(".archive/2026-12-19-r5-dataset-regroup/dataset/interim/work/a.json")
        stable = self.write("dataset/processed/stable/a.json")
        entry = {
            "id": "ev1",
            "edition": "e",
            "role": "evidence_file",
            "sha256": _sha(archived),
            "bytes": archived.stat().st_size,
            "media_type": "application/json",
            "source_path": "dataset/interim/work/a.json",
            "stable_path": "dataset/processed/stable/a.json",
            "archive_path": ".archive/2026-12-19-r5-dataset-regroup/dataset/interim/work/a.json",
            "action": "archive",
            "legacy_paths": ["dataset/interim/work/a.json"],
        }
        self.write_map([entry])
        self.assertEqual(common.resolve_data_path("dataset/interim/work/a.json"), stable)
        stable.unlink()
        self.assertEqual(common.resolve_data_path("dataset/interim/work/a.json"), archived)
        archived.unlink()
        self.assertEqual(common.resolve_data_path("dataset/interim/work/a.json"), source)
        source.unlink()
        with self.assertRaises(common.PathMappingError):
            common.resolve_data_path("dataset/interim/work/a.json")

    def test_archive_prefix_longest_prefix_and_exclude(self) -> None:
        archived = self.write(".archive/2026-12-19-r5-dataset-regroup/dataset/interim/codebuddy1/round3/a.json")
        kept = self.write("dataset/interim/codebuddy1/round3/keep.json")
        archive_root = ".archive/2026-12-19-r5-dataset-regroup"
        self.write_map([], [
            {
                "prefix": "dataset/interim/codebuddy1",
                "target_prefix": f"{archive_root}/dataset/interim/codebuddy1",
                "mode": "archive",
                "reason": "test prefix",
                "exclude": ["dataset/interim/codebuddy1/round4"],
            },
            {
                "prefix": "dataset/interim/codebuddy1/round3/keep.json",
                "target_prefix": f"{archive_root}/missing/keep.json",
                "mode": "keep",
                "reason": "longer prefix target missing falls back to existing original",
            },
        ])
        self.assertEqual(
            common.resolve_data_path("dataset/interim/codebuddy1/round3/a.json"),
            archived,
        )
        self.assertEqual(
            common.resolve_data_path("dataset/interim/codebuddy1/round3/keep.json"),
            kept,
        )

    def test_prefix_exclude_keeps_original_path(self) -> None:
        kept = self.write("dataset/interim/codebuddy1/round4/keep.json")
        archived = self.write(".archive/2026-12-19-r5-dataset-regroup/dataset/interim/codebuddy1/round3/a.json")
        archive_root = ".archive/2026-12-19-r5-dataset-regroup"
        self.write_map([], [{
            "prefix": "dataset/interim/codebuddy1",
            "target_prefix": f"{archive_root}/dataset/interim/codebuddy1",
            "mode": "archive",
            "reason": "test exclude",
            "exclude": ["dataset/interim/codebuddy1/round4"],
        }])
        self.assertEqual(common.resolve_data_path("dataset/interim/codebuddy1/round3/a.json"), archived)
        self.assertEqual(common.resolve_data_path("dataset/interim/codebuddy1/round4/keep.json"), kept)

    def test_unmapped_missing_raises_without_guessing(self) -> None:
        self.write_map([])
        with self.assertRaises(common.PathMappingError):
            common.resolve_data_path("dataset/raw/originals/does-not-exist.jpg")
        with self.assertRaises(common.PathMappingError):
            common.resolve_data_path("dataset/raw/originals/does-not-exist.jpg", verify_sha256="0" * 64)

    def test_rejects_parent_traversal_and_escape(self) -> None:
        self.write_map([])
        with self.assertRaises(common.PathMappingError):
            common.resolve_data_path("../outside.jpg")
        outside = self.root.parent / "outside-missing.jpg"
        with self.assertRaises(common.PathMappingError):
            common.resolve_data_path(str(outside))
        with self.assertRaises(common.PathMappingError):
            common._safe_inside_root(str(outside))
        self.write_map([{
            "id": "u-escape",
            "edition": "e",
            "role": "raw_original",
            "sha256": "0" * 64,
            "bytes": 1,
            "media_type": "image/jpeg",
            "source_path": "old/x.jpg",
            "stable_path": "../outside.jpg",
            "archive_path": None,
            "action": "move",
            "legacy_paths": [],
        }])
        with self.assertRaises(common.PathMappingError):
            common.resolve_data_path("old/x.jpg")

    def test_verify_sha256_mismatch_raises(self) -> None:
        stable = self.write("dataset/raw/originals/x.jpg", b"actual")
        self.write_map([{
            "id": "u3",
            "edition": "e",
            "role": "raw_original",
            "sha256": _sha(stable),
            "bytes": stable.stat().st_size,
            "media_type": "image/jpeg",
            "source_path": "old/x.jpg",
            "stable_path": "dataset/raw/originals/x.jpg",
            "archive_path": None,
            "action": "move",
            "legacy_paths": [],
        }])
        with self.assertRaises(common.PathMappingError):
            common.resolve_data_path("old/x.jpg", verify_sha256="0" * 64)
        self.assertEqual(common.resolve_data_path("old/x.jpg", verify_sha256=_sha(stable)), stable)

    def test_cache_reloads_after_map_change_and_clears(self) -> None:
        first = self.write("dataset/raw/originals/first.jpg", b"first")
        second = self.write("dataset/raw/originals/second.jpg", b"second")
        base_entry = {
            "id": "u4",
            "edition": "e",
            "role": "raw_original",
            "sha256": _sha(first),
            "bytes": first.stat().st_size,
            "media_type": "image/jpeg",
            "source_path": "old/x.jpg",
            "stable_path": "dataset/raw/originals/first.jpg",
            "archive_path": None,
            "action": "move",
            "legacy_paths": [],
        }
        self.write_map([base_entry])
        self.assertEqual(common.resolve_data_path("old/x.jpg"), first)
        changed = {**base_entry, "sha256": _sha(second), "bytes": second.stat().st_size, "stable_path": "dataset/raw/originals/second.jpg"}
        self.write_map([changed])
        stat = self.map_path.stat()
        os.utime(self.map_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
        self.assertEqual(common.resolve_data_path("old/x.jpg"), second)
        common.clear_path_map_cache()
        self.assertEqual(common.resolve_data_path("old/x.jpg"), second)


if __name__ == "__main__":
    unittest.main()
