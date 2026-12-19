"""Unit tests for new-layout path resolution and explicit legacy boundary."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src import dataset_layout as layout


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class DatasetLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.dataset = self.root / "dataset"
        self.metadata = self.dataset / "metadata"
        self.metadata.mkdir(parents=True)
        self.versions = {
            "schema_version": "dataset_versions_v1",
            "active": {"course1000": "course1000_v1_20261219"},
            "paths": {
                "course1000_active_image": "dataset/goggles/train/wearing/a.jpg",
            },
        }
        (self.metadata / "versions.json").write_text(json.dumps(self.versions), encoding="utf-8")
        self.image = self.dataset / "goggles/train/wearing/a.jpg"
        self.image.parent.mkdir(parents=True)
        self.image.write_bytes(b"image-bytes")

    def test_new_layout_metadata_and_direct_stable_path(self) -> None:
        self.assertTrue(layout.new_layout_present(self.root))
        self.assertEqual(layout.load_versions(self.root)["schema_version"], "dataset_versions_v1")
        self.assertEqual(
            layout.resolve_new_data_path(
                "dataset/goggles/train/wearing/a.jpg",
                root=self.root,
                verify_sha256=_sha(b"image-bytes"),
            ),
            self.image,
        )
        self.assertTrue(layout.is_new_stable_path("dataset/originals/images/a.jpg", root=self.root))

    def test_new_layout_alias_and_bad_sha_or_missing_file(self) -> None:
        self.assertEqual(
            layout.resolve_new_data_path("course1000_active_image", root=self.root),
            self.image,
        )
        with self.assertRaisesRegex(layout.DatasetLayoutError, "SHA-256 mismatch"):
            layout.resolve_new_data_path(
                "dataset/goggles/train/wearing/a.jpg",
                root=self.root,
                verify_sha256="0" * 64,
            )
        with self.assertRaisesRegex(layout.DatasetLayoutError, "does not exist"):
            layout.resolve_new_data_path("dataset/goggles/train/wearing/missing.jpg", root=self.root)

    def test_new_layout_rejects_legacy_escape_and_unknown_alias(self) -> None:
        for value in (
            "dataset/processed/course1000/a.jpg",
            "dataset/raw/originals/a.jpg",
            "dataset/interim/codebuddy1/a.jpg",
            ".cache/tests/a.jpg",
            ".archive/a.jpg",
            "dataset/path_map.v1.json",
            "../outside.jpg",
            "dataset/goggles/../../outside.jpg",
        ):
            with self.subTest(value=value), self.assertRaises(layout.DatasetLayoutError):
                layout.resolve_new_data_path(value, root=self.root)
        outside = self.root.parent / "outside-new-layout.jpg"
        outside.write_bytes(b"outside")
        self.addCleanup(lambda: outside.unlink(missing_ok=True))
        with self.assertRaisesRegex(layout.DatasetLayoutError, "outside repository root"):
            layout.resolve_new_data_path(outside, root=self.root)
        with self.assertRaisesRegex(layout.DatasetLayoutError, "known metadata alias"):
            layout.resolve_new_data_path("unknown_alias", root=self.root)

    def test_missing_versions_and_corrupt_metadata_fail_closed(self) -> None:
        (self.metadata / "versions.json").unlink()
        self.assertFalse(layout.new_layout_present(self.root))
        with self.assertRaisesRegex(layout.DatasetLayoutError, "missing"):
            layout.load_versions(self.root)
        (self.metadata / "versions.json").write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(layout.DatasetLayoutError, "non-empty object"):
            layout.load_versions(self.root)

    def test_resolution_prefers_new_layout_and_legacy_only_explicit_or_precutover(self) -> None:
        calls: list[tuple[object, str | None]] = []

        def legacy_resolver(value: object, *, verify_sha256: str | None = None) -> Path:
            calls.append((value, verify_sha256))
            return self.root / "legacy-target.jpg"

        # New layout present: direct new path works without touching path_map/legacy resolver.
        resolved = layout.resolve_data_path_with_layout(
            "dataset/goggles/train/wearing/a.jpg",
            root=self.root,
            legacy_resolver=legacy_resolver,
        )
        self.assertEqual(resolved, self.image)
        self.assertEqual(calls, [])

        # New layout present: legacy-looking path fails instead of falling back to path_map.
        with self.assertRaises(layout.DatasetLayoutError):
            layout.resolve_data_path_with_layout(
                "dataset/processed/course1000/a.jpg",
                root=self.root,
                legacy_resolver=legacy_resolver,
            )
        self.assertEqual(calls, [])

        # Explicit historical reproduction delegates to legacy resolver.
        reproduced = layout.resolve_data_path_with_layout(
            "dataset/processed/course1000/a.jpg",
            root=self.root,
            legacy_reproduction=True,
            legacy_resolver=legacy_resolver,
        )
        self.assertEqual(reproduced, self.root / "legacy-target.jpg")
        self.assertEqual(calls, [("dataset/processed/course1000/a.jpg", None)])
        calls.clear()

        # New layout absent: temporary pre-cutover compatibility delegates to legacy resolver.
        backup = (self.metadata / "versions.json").read_bytes()
        (self.metadata / "versions.json").unlink()
        try:
            resolved = layout.resolve_data_path_with_layout(
                "dataset/processed/course1000/a.jpg",
                root=self.root,
                verify_sha256="a" * 64,
                legacy_resolver=legacy_resolver,
            )
        finally:
            (self.metadata / "versions.json").write_bytes(backup)
        self.assertEqual(resolved, self.root / "legacy-target.jpg")
        self.assertEqual(calls, [("dataset/processed/course1000/a.jpg", "a" * 64)])


if __name__ == "__main__":
    unittest.main()
