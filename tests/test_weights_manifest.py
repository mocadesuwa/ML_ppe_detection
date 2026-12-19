"""Fail-closed tests for the single-demo weights manifest loader and runtime metadata."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from src.inference import goggles_reverse, goggles_yolo, weights_manifest as wm

ROLLBACK_SHA = "2488feb304b0188dd86dff4216cb8c91b796bd2aff7353e8328df4fcb9843645"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class WeightsManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "repo"
        self.weights = self.root / "weights"
        self.weights.mkdir(parents=True)
        self.payloads = {
            "weights/face.onnx": b"fixture-face-bytes",
            "weights/goggles.pt": b"fixture-classifier-bytes",
            "weights/reverse.pt": b"fixture-reverse-bytes",
        }
        for relative, payload in self.payloads.items():
            (self.root / relative).write_bytes(payload)
        self.manifest = {
            "schema_version": 1,
            "release": {
                "id": "course1000-e06-seed123-demo",
                "label": "course1000-e06-seed123-demo",
                "status": "demo_selection_not_production",
                "published": "2026-12-19",
                "model_name": "fixture-model",
                "architecture": "fixture-architecture",
                "training_dataset": {"id": "course1000_v1_20261219", "label": "course1000_v1_20261219"},
                "notes": "fixture notes",
            },
            "weights": [
                {
                    "role": "demo",
                    "component": "face_detection",
                    "id": "face",
                    "path": "weights/face.onnx",
                    "legacy_paths": ["weights/yolov8n-face.onnx"],
                    "sha256": _sha(self.payloads["weights/face.onnx"]),
                    "bytes": len(self.payloads["weights/face.onnx"]),
                    "format": "onnx",
                    "release": "course300-20261216",
                    "version": "course300-20261216",
                    "training_dataset": "course300_20261216",
                },
                {
                    "role": "demo",
                    "component": "classifier",
                    "id": "goggles",
                    "path": "weights/goggles.pt",
                    "legacy_paths": [],
                    "sha256": _sha(self.payloads["weights/goggles.pt"]),
                    "bytes": len(self.payloads["weights/goggles.pt"]),
                    "format": "pt",
                    "release": "course1000-e06-seed123-demo",
                    "version": "course1000-e06-seed123-demo",
                    "training_dataset": "course1000_v1_20261219",
                },
                {
                    "role": "demo",
                    "component": "reverse_exclusion",
                    "id": "reverse",
                    "path": "weights/reverse.pt",
                    "legacy_paths": ["weights/goggles-reverse-type.pt"],
                    "sha256": _sha(self.payloads["weights/reverse.pt"]),
                    "bytes": len(self.payloads["weights/reverse.pt"]),
                    "format": "pt",
                    "release": "course300-20261216",
                    "version": "course300-20261216",
                    "training_dataset": "course300_20261216",
                },
            ],
            "offline_evidence": {
                "archive_root": ".archive/weights/offline",
                "checksums_path": ".archive/weights/offline/CHECKSUMS.json",
                "loaded_as_active_weights": False,
                "rollback": {
                    "role": "rollback",
                    "component": "classifier",
                    "id": "goggles-reverse-v1",
                    "original_path": "weights/goggles-yolo11n-cls-reverse-v1.pt",
                    "archived_path": ".archive/weights/offline/goggles-yolo11n-cls-reverse-v1.pt",
                    "sha256": ROLLBACK_SHA,
                    "bytes": 3199713,
                    "version": "f067beb27e23-reverse-v1",
                    "training_dataset": "unknown",
                },
                "notes": "fixture offline evidence; never loaded as active weights",
            },
            "compatibility": {"single_demo_pipeline": True, "notes": ["fixture"]},
        }
        self.manifest_path = self.weights / "manifest.json"
        self.write_manifest()

    def expected_production(self) -> dict[str, str]:
        return {
            "weights/face.onnx": _sha(self.payloads["weights/face.onnx"]),
            "weights/goggles.pt": _sha(self.payloads["weights/goggles.pt"]),
            "weights/reverse.pt": _sha(self.payloads["weights/reverse.pt"]),
        }

    def write_manifest(self, overrides: dict | None = None) -> None:
        payload = copy.deepcopy(self.manifest)
        if overrides:
            payload.update(overrides)
        self.manifest_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def patch_fixed(self):
        return patch.dict(wm.FIXED_PRODUCTION_SHA256, self.expected_production(), clear=True)

    def load_fixture(self) -> dict:
        with self.patch_fixed():
            return wm.load_manifest(self.manifest_path)

    def test_real_manifest_loads_and_lookup_is_safe(self) -> None:
        manifest = wm.load_manifest()
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["release"]["id"], "course1000-e06-seed123-demo")
        self.assertEqual(
            set(manifest),
            {"schema_version", "release", "weights", "offline_evidence", "compatibility"},
        )
        for removed in ("candidates", "initialization", "rollback"):
            self.assertNotIn(removed, manifest)
        self.assertFalse(manifest["offline_evidence"]["loaded_as_active_weights"])
        self.assertEqual(
            {entry["path"] for entry in manifest["weights"]},
            {"weights/face.onnx", "weights/goggles.pt", "weights/reverse.pt"},
        )
        self.assertEqual(
            {entry["role"] for entry in manifest["weights"]},
            {"demo"},
        )
        components = {
            "weights/face.onnx": "face",
            "weights/goggles.pt": "classifier",
            "weights/reverse.pt": "reverse",
        }
        for legacy, canonical in wm.LEGACY_WEIGHT_ALIASES.items():
            entry = next(e for e in manifest["weights"] if e["path"] == canonical)
            self.assertIn(legacy, entry.get("legacy_paths", []))
            self.assertEqual(
                entry["sha256"],
                wm.production_sha256(components[canonical], manifest=manifest),
            )
            self.assertFalse((wm.project_root() / legacy).exists())

        classifier = wm.lookup_by_digest(wm.CLASSIFIER_SHA)
        self.assertIsNotNone(classifier)
        assert classifier is not None
        self.assertEqual(classifier["role"], "demo")
        self.assertEqual(classifier["component"], "classifier")
        self.assertEqual(classifier["version"], "course1000-e06-seed123-demo")
        self.assertEqual(classifier["training_dataset"], "course1000_v1_20261219")
        for forbidden in ("path", "legacy_paths", "local_path"):
            self.assertNotIn(forbidden, classifier)
        serialized = json.dumps(classifier, ensure_ascii=False)
        self.assertNotIn("weights", serialized)
        self.assertNotIn(".pt", serialized)
        self.assertNotIn(".onnx", serialized)
        self.assertNotIn(str(Path.cwd()), serialized)

        # Offline/rollback digests are never loaded or exposed as production metadata.
        self.assertIsNone(wm.lookup_by_digest(ROLLBACK_SHA))
        self.assertIsNone(wm.lookup_by_digest(wm.PREVIOUS_DEFAULT_CLASSIFIER_SHA))
        self.assertEqual(
            wm.classifier_metadata(ROLLBACK_SHA),
            {"model_version": "unregistered", "training_dataset": "unregistered"},
        )
        self.assertIsNone(wm.lookup_by_digest("0" * 64))
        with self.assertRaises(ValueError):
            wm.lookup_by_digest("not-a-digest")
        self.assertEqual(
            wm.classifier_metadata("0" * 64),
            {"model_version": "unregistered", "training_dataset": "unregistered"},
        )
        self.assertEqual(
            wm.classifier_metadata(wm.CLASSIFIER_SHA),
            {"model_version": "course1000-e06-seed123-demo", "training_dataset": "course1000_v1_20261219"},
        )

    def test_missing_manifest_and_invalid_json_fail_closed(self) -> None:
        missing = self.root / "missing-manifest.json"
        with self.assertRaisesRegex(ValueError, "not found"):
            wm.load_manifest(missing)
        broken = self.weights / "broken.json"
        broken.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid weights manifest JSON"):
            wm.load_manifest(broken)
        manifest = self.load_fixture()
        self.assertEqual(manifest["schema_version"], 1)

    def test_missing_files_tampered_sha_and_bytes_fail_closed(self) -> None:
        with self.patch_fixed():
            # Missing production file.
            face = self.root / "weights/face.onnx"
            original = face.read_bytes()
            face.unlink()
            with self.assertRaisesRegex(ValueError, "file is missing"):
                wm.load_manifest(self.manifest_path)
            face.write_bytes(original)

            # Same-size tamper triggers the SHA check (not only bytes check).
            face.write_bytes(b"X" * len(original))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                wm.load_manifest(self.manifest_path)
            face.write_bytes(original)

            # Byte count drift in the manifest itself.
            mutated = copy.deepcopy(self.manifest)
            mutated["weights"][0]["bytes"] = 1
            self.write_manifest(mutated)
            with self.assertRaisesRegex(ValueError, "bytes mismatch"):
                wm.load_manifest(self.manifest_path)
            self.write_manifest()
            self.assertEqual(wm.load_manifest(self.manifest_path)["schema_version"], 1)

    def test_offline_evidence_files_are_not_required_or_validated_as_active_weights(self) -> None:
        with self.patch_fixed():
            # No legacy alias/rollback archive files exist in this fixture; loading still succeeds.
            self.assertFalse((self.root / ".archive").exists())
            manifest = wm.load_manifest(self.manifest_path)
            self.assertIn("rollback", manifest["offline_evidence"])
            # Pointing offline evidence at nonexistent/hypothetical paths does not affect active validation.
            mutated = copy.deepcopy(self.manifest)
            mutated["offline_evidence"]["rollback"]["archived_path"] = ".archive/weights/offline/missing.pt"
            mutated["offline_evidence"]["rollback"]["sha256"] = "0" * 64
            self.write_manifest(mutated)
            loaded = wm.load_manifest(self.manifest_path)
            self.assertEqual(
                loaded["offline_evidence"]["rollback"]["archived_path"],
                ".archive/weights/offline/missing.pt",
            )
            self.write_manifest()

    def test_invalid_schema_fields_paths_and_drift_fail_closed(self) -> None:
        with self.patch_fixed():
            cases: list[tuple[str, dict, str]] = []

            def add(name: str, mutator, pattern: str) -> None:
                payload = copy.deepcopy(self.manifest)
                mutator(payload)
                cases.append((name, payload, pattern))

            add("schema", lambda p: p.update(schema_version=2), "Unsupported weights manifest schema_version")
            add("release", lambda p: p["release"].pop("id"), "release.id")
            add("release-dataset", lambda p: p["release"].update(training_dataset="x"), "release.training_dataset")
            add("weights-count", lambda p: p["weights"].pop(), "exactly three demo entries")
            add("role", lambda p: p["weights"][0].update(role="production"), "role must be 'demo'")
            add("component", lambda p: p["weights"][0].pop("component"), "component")
            add("duplicate-component", lambda p: p["weights"][1].update(component="face_detection"), "Duplicate weights manifest component")
            add("missing-path-key", lambda p: p["weights"][0].pop("path"), "path must be one of")
            add("absolute-path", lambda p: p["weights"][0].update(path="C:/weights/face.onnx"), "path must be one of")
            add("escape-path", lambda p: p["weights"][0].update(path="../weights/face.onnx"), "path must be one of")
            add("wrong-canonical-path", lambda p: p["weights"][0].update(path="weights/other.onnx"), "path must be one of")
            add("duplicate-path", lambda p: p["weights"][1].update(path="weights/face.onnx"), "Duplicate weights manifest active path")
            add("bad-sha", lambda p: p["weights"][0].update(sha256="z" * 64), "Invalid weights manifest sha256")
            add("short-sha", lambda p: p["weights"][0].update(sha256="abc"), "Invalid weights manifest sha256")
            add("undoctor-bytes", lambda p: p["weights"][0].update(bytes=-1), "Invalid weights manifest bytes")
            add("undoctor-version", lambda p: p["weights"][0].pop("version"), "version")
            add("undoctor-dataset", lambda p: p["weights"][0].pop("training_dataset"), "training_dataset")
            add("legacy-unsafe", lambda p: p["weights"][0].update(legacy_paths=["../legacy.onnx"]), "Unsafe weights manifest path")
            add("legacy-cross-component", lambda p: p["weights"][1].update(legacy_paths=["weights/yolov8n-face.onnx"]), "does not alias")
            add("legacy-unknown", lambda p: p["weights"][0].update(legacy_paths=["weights/other.onnx"]), "not a registered documentation alias")
            add("offline-type", lambda p: p.update(offline_evidence=[]), "offline_evidence must be a non-empty object")
            add(
                "offline-active",
                lambda p: p["offline_evidence"].update(loaded_as_active_weights=True),
                "must not be marked as active weights",
            )
            add("compatibility-type", lambda p: p.update(compatibility=3), "compatibility must be a string, list or object")
            add("removed-candidates", lambda p: p.update(candidates=[]), "legacy active field: candidates")
            add("removed-initialization", lambda p: p.update(initialization=[]), "legacy active field: initialization")
            add("removed-rollback", lambda p: p.update(rollback={}), "legacy active field: rollback")

            # Manifest SHA drift: entry claims the digest of a different, valid file.
            def drift(payload: dict) -> None:
                payload["weights"][0]["sha256"] = _sha(b"different bytes")

            add("manifest-drift", drift, "SHA-256 drift")

            for name, payload, pattern in cases:
                with self.subTest(name=name):
                    self.write_manifest(payload)
                    with self.assertRaisesRegex(ValueError, pattern):
                        wm.load_manifest(self.manifest_path)
            self.write_manifest()
            self.assertEqual(wm.load_manifest(self.manifest_path)["schema_version"], 1)

    def test_legacy_alias_mapping_and_release_path_classification(self) -> None:
        self.assertFalse(any((self.root / legacy).exists() for legacy in wm.LEGACY_WEIGHT_ALIASES))
        for legacy, canonical in wm.LEGACY_WEIGHT_ALIASES.items():
            component = {
                "weights/face.onnx": "face",
                "weights/goggles.pt": "classifier",
                "weights/reverse.pt": "reverse",
            }[canonical]
            with self.subTest(legacy=legacy):
                self.assertEqual(wm.classify_weight_path(legacy, component), canonical)
                self.assertEqual(wm.classify_weight_path(Path(legacy), component), canonical)
                absolute = self.root / legacy
                self.assertEqual(wm.classify_weight_path(absolute, component, root=self.root), canonical)
                self.assertTrue(wm.is_release_weight_path(legacy, component, root=self.root))
                other = next(c for c in ("face", "classifier", "reverse") if c != component)
                self.assertIsNone(wm.classify_weight_path(legacy, other, root=self.root))
        self.assertEqual(wm.classify_weight_path("weights/face.onnx", "face", root=self.root), "weights/face.onnx")
        self.assertIsNone(wm.classify_weight_path("weights/goggles-yolo11n-cls-reverse-v1.pt", "classifier", root=self.root))
        self.assertIsNone(wm.classify_weight_path("weights/goggles-yolo11n-cls-course300.pt", "classifier", root=self.root))
        self.assertIsNone(wm.classify_weight_path("results/candidate.pt", "classifier", root=self.root))
        self.assertIsNone(
            wm.classify_weight_path(self.root / "results/candidate.pt", "classifier", root=self.root)
        )


class RuntimeInfoTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.face = root / "face.onnx"
        self.classifier = root / "classifier.pt"
        self.reverse = root / "reverse.pt"
        self.face.write_bytes(b"custom-face")
        self.classifier.write_bytes(b"custom-classifier")
        self.reverse.write_bytes(b"custom-reverse")
        self.reverse_sha = _sha(b"custom-reverse")
        self.image = io.BytesIO()
        Image.new("RGB", (32, 32), (128, 128, 128)).save(self.image, format="PNG")
        self.png = self.image.getvalue()

    def make_custom_model(self):
        with patch("src.inference.goggles_reverse.REVERSE_SHA", self.reverse_sha):
            return goggles_yolo.create_inference_pipeline(
                "cpu",
                face_weights=self.face,
                classifier_weights=self.classifier,
                reverse_weights=self.reverse,
            )

    def test_custom_weights_are_unregistered_and_never_leak_paths(self) -> None:
        model = self.make_custom_model()
        info = model.runtime_info()
        self.assertEqual(
            info,
            {
                "model_version": "unregistered",
                "training_dataset": "unregistered",
                "device": "cpu",
                "status": "standby",
            },
        )
        self.assertEqual(set(info), {"model_version", "training_dataset", "device", "status"})
        serialized = json.dumps(info, ensure_ascii=False)
        for forbidden in (str(self.face.parent), ".pt", ".onnx", "weights/", "custom-classifier"):
            self.assertNotIn(forbidden, serialized)
        # runtime_info returns fresh dictionaries each call.
        self.assertIsNot(model.runtime_info(), info)

    def test_runtime_info_uses_cached_metadata_without_reloading_manifest(self) -> None:
        model = self.make_custom_model()
        with patch.object(wm, "classifier_metadata", side_effect=AssertionError("manifest reload")):
            info = model.runtime_info()
        self.assertEqual(info["model_version"], "unregistered")
        self.assertEqual(info["training_dataset"], "unregistered")

    def test_device_selected_once_at_init_and_reused(self) -> None:
        with patch.object(goggles_yolo, "select_device", return_value=1) as select, patch(
            "src.inference.goggles_reverse.REVERSE_SHA", self.reverse_sha
        ):
            model = goggles_yolo.create_inference_pipeline(
                "0",
                face_weights=self.face,
                classifier_weights=self.classifier,
                reverse_weights=self.reverse,
            )
            self.assertEqual(select.call_count, 1)
            self.assertEqual(model.runtime_info()["device"], "cuda:1")
            fake_classifier = SimpleNamespace(names={0: "wearing", 1: "not_wearing"})
            fake_modules = {
                "torch": SimpleNamespace(set_num_threads=Mock()),
                "ultralytics": SimpleNamespace(YOLO=Mock(return_value=fake_classifier)),
            }
            with (
                patch.dict(sys.modules, fake_modules),
                patch.object(goggles_yolo, "local_caches", return_value=None),
            ):
                model._load_classifier()
            self.assertEqual(select.call_count, 1)
            self.assertEqual(model.runtime_info()["status"], "loaded")
            self.assertEqual(model.runtime_info()["device"], "cuda:1")
        with (
            patch.object(goggles_yolo, "select_device", side_effect=RuntimeError("CUDA unavailable")),
            patch("src.inference.goggles_reverse.REVERSE_SHA", self.reverse_sha),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                goggles_yolo.create_inference_pipeline(
                    "0",
                    face_weights=self.face,
                    classifier_weights=self.classifier,
                    reverse_weights=self.reverse,
                )

    def test_status_transitions_standby_loaded_and_error(self) -> None:
        model = self.make_custom_model()
        self.assertEqual(model.runtime_info()["status"], "standby")
        fake_classifier = SimpleNamespace(names={0: "not_wearing", 1: "wearing"})
        with (
            patch("src.inference.goggles_reverse.REVERSE_SHA", self.reverse_sha),
            patch.dict(
                sys.modules,
                {
                    "torch": SimpleNamespace(set_num_threads=Mock()),
                    "ultralytics": SimpleNamespace(YOLO=Mock(return_value=fake_classifier)),
                },
            ),
            patch.object(goggles_yolo, "local_caches", return_value=None),
        ):
            model._load_classifier()
        self.assertEqual(model.runtime_info()["status"], "loaded")
        self.assertIs(model.classifier, fake_classifier)

        broken = self.make_custom_model()
        with (
            patch.dict(
                sys.modules,
                {
                    "torch": SimpleNamespace(set_num_threads=Mock()),
                    "ultralytics": SimpleNamespace(YOLO=Mock(side_effect=RuntimeError("load boom"))),
                },
            ),
            patch.object(goggles_yolo, "local_caches", return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, "load boom"):
                broken._load_classifier()
        self.assertEqual(broken.runtime_info()["status"], "error")

    def test_prediction_model_load_failure_marks_error(self) -> None:
        model = self.make_custom_model()
        model.face = None
        self.face.write_bytes(b"tampered-face")
        with self.assertRaisesRegex(RuntimeError, "face weights changed"):
            model.predict(self.png)
        self.assertEqual(model.runtime_info()["status"], "error")

    def test_production_weights_report_manifest_metadata(self) -> None:
        model = goggles_yolo.create_inference_pipeline("cpu")
        info = model.runtime_info()
        self.assertEqual(
            info,
            {
                "model_version": "course1000-e06-seed123-demo",
                "training_dataset": "course1000_v1_20261219",
                "device": "cpu",
                "status": "standby",
            },
        )
        self.assertEqual(
            model.face_digest,
            "fd27189bfe5750a017648445700473459a6d02e7c3b0a3bfd8a54af77dd3b046",
        )
        self.assertEqual(
            model.classifier_digest,
            "d863fb2574ab3ebdc289196de4d6259e243afe058b1c02d7ac53b653ef593bff",
        )
        self.assertEqual(Path(model.face_weights).name, "face.onnx")
        self.assertEqual(Path(model.classifier_weights).name, "goggles.pt")
        self.assertEqual(Path(model.reverse_weights).name, "reverse.pt")


if __name__ == "__main__":
    unittest.main()
