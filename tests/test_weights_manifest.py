"""Fail-closed tests for the weights manifest loader and runtime metadata."""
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
            "weights/goggles-yolo11n-cls-reverse-v1.pt": b"fixture-rollback-bytes",
        }
        for relative, payload in self.payloads.items():
            (self.root / relative).write_bytes(payload)
        self.manifest = {
            "schema_version": 1,
            "release": {
                "id": "course300-20261216",
                "label": "course300-20261216",
                "status": "production",
                "published": "2026-12-16",
                "model_name": "fixture-model",
                "architecture": "fixture-architecture",
                "training_dataset": {"id": "course300_20261216", "label": "course300_20261216"},
                "notes": "fixture notes",
            },
            "weights": [
                {
                    "role": "production",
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
                    "role": "production",
                    "component": "classifier",
                    "id": "goggles",
                    "path": "weights/goggles.pt",
                    "legacy_paths": ["weights/goggles-yolo11n-cls-course300.pt"],
                    "sha256": _sha(self.payloads["weights/goggles.pt"]),
                    "bytes": len(self.payloads["weights/goggles.pt"]),
                    "format": "pt",
                    "release": "course300-20261216",
                    "version": "course300-20261216",
                    "training_dataset": "course300_20261216",
                },
                {
                    "role": "production",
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
            "rollback": {
                "role": "rollback",
                "component": "classifier",
                "id": "goggles-reverse-v1",
                "path": wm.ROLLBACK_CLASSIFIER_PATH,
                "legacy_paths": [],
                "sha256": _sha(self.payloads[wm.ROLLBACK_CLASSIFIER_PATH]),
                "bytes": len(self.payloads[wm.ROLLBACK_CLASSIFIER_PATH]),
                "format": "pt",
                "release": "f067beb27e23-reverse-v1",
                "version": "f067beb27e23-reverse-v1",
                "training_dataset": "unknown",
            },
            "candidates": [],
            "initialization": [],
            "compatibility": {},
        }
        self.manifest_path = self.weights / "manifest.json"
        self.write_manifest()

    def expected_production(self) -> dict[str, str]:
        return {
            "weights/face.onnx": _sha(self.payloads["weights/face.onnx"]),
            "weights/goggles.pt": _sha(self.payloads["weights/goggles.pt"]),
            "weights/reverse.pt": _sha(self.payloads["weights/reverse.pt"]),
        }

    def expected_rollback(self) -> dict[str, str]:
        return {wm.ROLLBACK_CLASSIFIER_PATH: _sha(self.payloads[wm.ROLLBACK_CLASSIFIER_PATH])}

    def write_manifest(self, overrides: dict | None = None) -> None:
        payload = copy.deepcopy(self.manifest)
        if overrides:
            payload.update(overrides)
        self.manifest_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def patch_fixed(self):
        return (
            patch.dict(wm.FIXED_PRODUCTION_SHA256, self.expected_production(), clear=True),
            patch.dict(wm.FIXED_ROLLBACK_SHA256, self.expected_rollback(), clear=True),
        )

    def load_fixture(self) -> dict:
        production_patch, rollback_patch = self.patch_fixed()
        with production_patch, rollback_patch:
            return wm.load_manifest(self.manifest_path)

    def test_real_manifest_loads_and_lookup_is_safe(self) -> None:
        manifest = wm.load_manifest()
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["release"]["id"], "course300-20261216")
        self.assertEqual(
            {entry["path"] for entry in manifest["weights"]},
            {"weights/face.onnx", "weights/goggles.pt", "weights/reverse.pt"},
        )
        self.assertEqual(
            {entry["role"] for entry in manifest["weights"]},
            {"production"},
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

        classifier = wm.lookup_by_digest(wm.CLASSIFIER_SHA)
        self.assertIsNotNone(classifier)
        assert classifier is not None
        self.assertEqual(classifier["role"], "production")
        self.assertEqual(classifier["component"], "classifier")
        self.assertEqual(classifier["version"], "course300-20261216")
        self.assertEqual(classifier["training_dataset"], "course300_20261216")
        for forbidden in ("path", "legacy_paths", "local_path"):
            self.assertNotIn(forbidden, classifier)
        serialized = json.dumps(classifier, ensure_ascii=False)
        self.assertNotIn("weights", serialized)
        self.assertNotIn(".pt", serialized)
        self.assertNotIn(".onnx", serialized)
        self.assertNotIn(str(Path.cwd()), serialized)

        rollback = wm.lookup_by_digest(wm.ROLLBACK_CLASSIFIER_SHA)
        self.assertIsNotNone(rollback)
        assert rollback is not None
        self.assertEqual(rollback["role"], "rollback")
        self.assertEqual(rollback["version"], "f067beb27e23-reverse-v1")
        self.assertEqual(rollback["training_dataset"], "unknown")
        self.assertNotIn("path", rollback)
        self.assertIsNone(wm.lookup_by_digest("0" * 64))
        with self.assertRaises(ValueError):
            wm.lookup_by_digest("not-a-digest")
        self.assertEqual(
            wm.classifier_metadata("0" * 64),
            {"model_version": "unregistered", "training_dataset": "unregistered"},
        )
        self.assertEqual(
            wm.classifier_metadata(wm.CLASSIFIER_SHA),
            {"model_version": "course300-20261216", "training_dataset": "course300_20261216"},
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
        production_patch, rollback_patch = self.patch_fixed()
        with production_patch, rollback_patch:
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

            # Missing rollback file.
            rollback_path = self.root / wm.ROLLBACK_CLASSIFIER_PATH
            rollback_bytes = rollback_path.read_bytes()
            rollback_path.unlink()
            with self.assertRaisesRegex(ValueError, "file is missing"):
                wm.load_manifest(self.manifest_path)
            rollback_path.write_bytes(rollback_bytes)
            rollback_path.write_bytes(b"Y" * len(rollback_bytes))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                wm.load_manifest(self.manifest_path)
            rollback_path.write_bytes(rollback_bytes)
            self.assertEqual(wm.load_manifest(self.manifest_path)["schema_version"], 1)

    def test_invalid_schema_fields_paths_and_drift_fail_closed(self) -> None:
        with self.patch_fixed()[0], self.patch_fixed()[1]:
            cases: list[tuple[str, dict, str]] = []

            def add(name: str, mutator, pattern: str) -> None:
                payload = copy.deepcopy(self.manifest)
                mutator(payload)
                cases.append((name, payload, pattern))

            add("schema", lambda p: p.update(schema_version=2), "Unsupported weights manifest schema_version")
            add("release", lambda p: p["release"].pop("id"), "release.id")
            add("release-dataset", lambda p: p["release"].update(training_dataset="x"), "release.training_dataset")
            add("weights-count", lambda p: p["weights"].pop(), "exactly three production entries")
            add("role", lambda p: p["weights"][0].update(role="candidate"), "role must be 'production'")
            add("component", lambda p: p["weights"][0].pop("component"), "component")
            add("duplicate-component", lambda p: p["weights"][1].update(component="face_detection"), "Duplicate weights manifest component")
            add("missing-path-key", lambda p: p["weights"][0].pop("path"), "path must be one of")
            add("absolute-path", lambda p: p["weights"][0].update(path="C:/weights/face.onnx"), "path must be one of")
            add("escape-path", lambda p: p["weights"][0].update(path="../weights/face.onnx"), "path must be one of")
            add("wrong-canonical-path", lambda p: p["weights"][0].update(path="weights/other.onnx"), "path must be one of")
            add("duplicate-path", lambda p: p["weights"][1].update(path="weights/face.onnx"), "Duplicate weights manifest production path")
            add("bad-sha", lambda p: p["weights"][0].update(sha256="z" * 64), "Invalid weights manifest sha256")
            add("short-sha", lambda p: p["weights"][0].update(sha256="abc"), "Invalid weights manifest sha256")
            add("undoctor-bytes", lambda p: p["weights"][0].update(bytes=-1), "Invalid weights manifest bytes")
            add("undoctor-version", lambda p: p["weights"][0].pop("version"), "version")
            add("undoctor-dataset", lambda p: p["weights"][0].pop("training_dataset"), "training_dataset")
            add("legacy-unsafe", lambda p: p["weights"][0].update(legacy_paths=["../legacy.onnx"]), "Unsafe weights manifest path")
            add("legacy-cross-component", lambda p: p["weights"][1].update(legacy_paths=["weights/yolov8n-face.onnx"]), "does not alias")
            add("rollback-empty", lambda p: p.update(rollback=[]), "must not be empty")
            add("rollback-path", lambda p: p["rollback"].update(path="weights/other.pt"), "rollback SHA-256 drift")
            add("candidates-type", lambda p: p.update(candidates={}), "candidates must be a list")
            add("initialization-type", lambda p: p.update(initialization="x"), "initialization must be a list or object")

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
        self.assertIsNone(wm.classify_weight_path("results/candidate.pt", "classifier", root=self.root))
        self.assertIsNone(
            wm.classify_weight_path(self.root / "results/candidate.pt", "classifier", root=self.root)
        )

    def _ensemble_candidate(self) -> dict:
        member_payloads = {
            "results/r6_ensemble/member_a.pt": b"ensemble-member-a",
            "results/r6_ensemble/member_b.pt": b"ensemble-member-b",
        }
        members = []
        for relative, payload in member_payloads.items():
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            members.append({"path": relative, "sha256": _sha(payload), "role": "classifier_member"})
        return {
            "id": "r6-s2-ensemble-preview",
            "kind": "ensemble",
            "component": "classifier",
            "eligible_default": False,
            "status": "candidate_preview",
            "members": members,
            "aggregation": {"method": "mean_probabilities", "labels": ["not_wearing", "wearing"]},
            "thresholds": {"wearing": 0.60, "unknown": {"rule": "max_probability_lt", "value": 0.55}},
            "reverse": {"enabled": True, "policy": "existing_veto"},
            "notes": "val-selected preview; not released; historical test access recorded",
        }

    def test_ensemble_candidate_schema_validates_members_without_changing_defaults(self) -> None:
        candidate = self._ensemble_candidate()
        self.write_manifest({"candidates": [candidate]})
        production_patch, rollback_patch = self.patch_fixed()
        with production_patch, rollback_patch:
            manifest = wm.load_manifest(self.manifest_path)
            # Candidate members are validated but never exposed as production metadata.
            member_sha = candidate["members"][0]["sha256"]
            self.assertIsNone(wm.lookup_by_digest(member_sha, manifest))
            # A weights/-prefixed member path is also a valid repository-relative path.
            updated = copy.deepcopy(candidate)
            updated["members"][1] = {
                "path": "weights/goggles.pt",
                "sha256": _sha(self.payloads["weights/goggles.pt"]),
                "role": "shared_release_member",
            }
            self.write_manifest({"candidates": [updated]})
            self.assertEqual(wm.load_manifest(self.manifest_path)["candidates"][0]["id"], candidate["id"])
        self.write_manifest()

    def test_round6_s2_candidate_shape_is_accepted(self) -> None:
        legacy_name = "weights/goggles-yolo11n-cls-course300.pt"
        (self.root / legacy_name).write_bytes(self.payloads["weights/goggles.pt"])
        member_paths = ["results/r6_ensemble/member_a.pt", "results/r6_ensemble/member_b.pt"]
        base = self._ensemble_candidate()
        members = list(base["members"])
        members.append(
            {
                "path": legacy_name,
                "sha256": _sha(self.payloads["weights/goggles.pt"]),
                "role": "member",
            }
        )
        for member in members[:2]:
            member["role"] = "member"
        candidate = {
            "id": "round6-s2-ens3-binary60",
            "kind": "ensemble",
            "role": "candidate",
            "component": "classifier",
            "eligible_default": False,
            "status": "not_released_nonreal_holdout_target_not_met",
            "members": members,
            "aggregation": {"method": "mean_probabilities", "labels": ["not_wearing", "wearing"]},
            "thresholds": {"wearing": 0.60, "else": "not_wearing", "unknown": None},
            "reverse": {"enabled": True, "policy": "existing_veto"},
            "notes": ["val-selected preview", "not released; historical test accessed"],
        }
        self.write_manifest({"candidates": [candidate]})
        production_patch, rollback_patch = self.patch_fixed()
        with production_patch, rollback_patch:
            manifest = wm.load_manifest(self.manifest_path)
        self.assertEqual(manifest["candidates"][0]["id"], "round6-s2-ens3-binary60")
        self.assertEqual(len(manifest["candidates"][0]["members"]), 3)
        self.assertIsNone(wm.lookup_by_digest(members[0]["sha256"], manifest))
        self.assertEqual(
            wm.lookup_by_digest(_sha(self.payloads["weights/goggles.pt"]), manifest)["role"],
            "production",
        )
        self.write_manifest()

    def test_invalid_ensemble_candidate_fails_closed(self) -> None:
        base_candidate = self._ensemble_candidate()
        production_patch, rollback_patch = self.patch_fixed()
        with production_patch, rollback_patch:
            cases: list[tuple[str, dict, str]] = []

            def add_case(name: str, mutator, pattern: str) -> None:
                candidate = copy.deepcopy(base_candidate)
                mutator(candidate)
                cases.append((name, {"candidates": [candidate]}, pattern))

            add_case("eligible-default", lambda c: c.update(eligible_default=True), "eligible_default must be false")
            add_case("component", lambda c: c.update(component="face_detection"), "component must be 'classifier'")
            add_case("missing-status", lambda c: c.pop("status"), "missing required field")
            add_case("missing-notes", lambda c: c.pop("notes"), "missing required field")
            add_case("empty-notes", lambda c: c.update(notes="  "), "notes")
            add_case("members-empty", lambda c: c.update(members=[]), "members must be a non-empty list")
            add_case("member-missing-role", lambda c: c["members"][0].pop("role"), "missing required field")
            add_case("member-absolute", lambda c: c["members"][0].update(path="C:/tmp/member.pt"), "repository-relative")
            add_case("member-escape", lambda c: c["members"][0].update(path="../member.pt"), "Unsafe")
            add_case(
                "member-missing-file",
                lambda c: c["members"][0].update(path="results/r6_ensemble/missing.pt"),
                "file is missing",
            )
            add_case(
                "member-sha-mismatch",
                lambda c: c["members"][0].update(sha256="0" * 64),
                "SHA-256 mismatch",
            )
            add_case("member-bad-sha", lambda c: c["members"][0].update(sha256="xyz"), "Invalid weights manifest sha256")
            add_case("member-duplicate-path", lambda c: c["members"][1].update(path=c["members"][0]["path"]), "Duplicate ensemble candidate member path")
            add_case("member-duplicate-sha", lambda c: c["members"][1].update(sha256=c["members"][0]["sha256"]), "Duplicate ensemble candidate member sha256")
            add_case("aggregation-method", lambda c: c["aggregation"].update(method="median"), "mean_probabilities")
            add_case("aggregation-labels", lambda c: c["aggregation"].update(labels=["wearing", "not_wearing"]), "aggregation.labels")
            add_case("thresholds-empty", lambda c: c.update(thresholds={}), "thresholds must be a non-empty object")
            add_case("thresholds-nan", lambda c: c.update(thresholds={"wearing": float("nan")}), "Invalid ensemble candidate threshold")
            add_case("thresholds-object-invalid-key", lambda c: c.update(thresholds={"": 0.6}), "Invalid ensemble candidate threshold key")
            add_case("reverse-enabled", lambda c: c["reverse"].update(enabled="yes"), "reverse.enabled must be a boolean")
            add_case("reverse-policy", lambda c: c["reverse"].update(policy="promote"), "reverse.policy must be 'existing_veto'")
            for name, override, pattern in cases:
                with self.subTest(name=name):
                    self.write_manifest(override)
                    with self.assertRaisesRegex(ValueError, pattern):
                        wm.load_manifest(self.manifest_path)

            # Member-weighted files are re-hashed on the full load path.
            self.write_manifest({"candidates": [base_candidate]})
            member_path = self.root / base_candidate["members"][0]["path"]
            original = member_path.read_bytes()
            member_path.write_bytes(b"X" * len(original))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                wm.load_manifest(self.manifest_path)
            member_path.write_bytes(original)
            self.write_manifest()
            self.assertEqual(wm.load_manifest(self.manifest_path)["schema_version"], 1)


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
                "model_version": "course300-20261216",
                "training_dataset": "course300_20261216",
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
            "23f84b58eb3cd3c6a9891d3d1984ccce5386f0c2bef9301c09a919a4581bdac3",
        )
        self.assertEqual(Path(model.face_weights).name, "face.onnx")
        self.assertEqual(Path(model.classifier_weights).name, "goggles.pt")
        self.assertEqual(Path(model.reverse_weights).name, "reverse.pt")


if __name__ == "__main__":
    unittest.main()
