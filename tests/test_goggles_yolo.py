"""Protect the public two-stage YOLO inference contract without model files."""
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from src.common import project_path
from src.inference import goggles_yolo as yolo
from src.inference import goggles_rotation as rotation
from scripts.goggles_training import Face, crop as training_crop


class GogglesYoloTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        face, classifier = root / "face.onnx", root / "goggles.pt"
        face.write_bytes(b"test face")
        classifier.write_bytes(b"test classifier")
        reverse = root / "reverse.pt"
        reverse.write_bytes(b"test reverse")
        with patch(
            "src.inference.goggles_reverse.REVERSE_SHA", hashlib.sha256(b"test reverse").hexdigest()
        ):
            self.model = yolo.create_inference_pipeline(
                "cpu",
                face_weights=face,
                classifier_weights=classifier,
                reverse_weights=reverse,
            )
        self.model.reverse_model = Mock(), 0
        self.set_reverse_scores(.1, .1)
        self.network = Mock()
        self.prediction = np.zeros((1, 5, 8400), np.float32)
        self.network.forward.return_value = self.prediction
        self.model.face = self.network
        self.model.classifier = Mock()
        self.model.device = "cuda:0"  # Eager gate results still report CPU.
        image = io.BytesIO()
        # Neutral flat frame passes the real validity gates; no gate monkeypatch is needed.
        Image.new("RGB", (320, 160), (128, 128, 128)).save(image, format="PNG")
        self.image = image.getvalue()

    def set_reverse_scores(self, *scores):
        self.model.reverse_model[0].predict.return_value = [
            SimpleNamespace(probs=SimpleNamespace(data=[score])) for score in scores
        ]

    def test_factory_rejects_missing_or_mismatched_reverse_weights(self):
        reverse = self.model.reverse_weights
        for path in (reverse.with_name("missing.pt"), reverse):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "Missing or invalid reverse eyewear weights"):
                    yolo.create_inference_pipeline(
                        "cpu",
                        face_weights=self.model.face_weights,
                        classifier_weights=self.model.classifier_weights,
                        reverse_weights=path,
                    )

    def test_canonical_defaults_use_manifest_release_weights(self):
        model = yolo.create_inference_pipeline("cpu")
        self.assertEqual(model.face_weights, Path(yolo.FACE_WEIGHTS).resolve())
        self.assertEqual(model.classifier_weights, Path(yolo.CLASSIFIER_WEIGHTS).resolve())
        self.assertEqual(model.reverse_weights, Path(yolo.REVERSE_WEIGHTS).resolve())
        self.assertEqual(model.face_digest, yolo.FACE_SHA)
        self.assertEqual(model.classifier_digest, yolo.CLASSIFIER_SHA)
        self.assertEqual(
            model.runtime_info(),
            {
                "model_version": "course1000-e06-seed123-demo",
                "training_dataset": "course1000_v1_20261219",
                "device": "cpu",
                "status": "standby",
            },
        )
        self.assertNotIn(str(Path.cwd()), json.dumps(model.runtime_info()))

    def test_face_and_reverse_legacy_aliases_resolve_without_old_files(self):
        legacy_paths = (
            Path("weights/yolov8n-face.onnx"),
            Path("weights/goggles-reverse-type.pt"),
        )
        self.assertFalse(any(path.exists() for path in legacy_paths))
        model = yolo.create_inference_pipeline(
            "cpu",
            face_weights=legacy_paths[0],
            reverse_weights=legacy_paths[1],
        )
        self.assertEqual(model.face_weights, Path(yolo.FACE_WEIGHTS).resolve())
        self.assertEqual(model.classifier_weights, Path(yolo.CLASSIFIER_WEIGHTS).resolve())
        self.assertEqual(model.reverse_weights, Path(yolo.REVERSE_WEIGHTS).resolve())
        self.assertEqual(model.face_weights.name, "face.onnx")
        self.assertEqual(model.classifier_weights.name, "goggles.pt")
        self.assertEqual(model.reverse_weights.name, "reverse.pt")
        self.assertEqual(model.face_digest, yolo.FACE_SHA)
        self.assertEqual(model.classifier_digest, yolo.CLASSIFIER_SHA)
        self.assertEqual(model.runtime_info()["model_version"], "course1000-e06-seed123-demo")
        self.assertEqual(model.runtime_info()["training_dataset"], "course1000_v1_20261219")

    def test_old_course300_classifier_alias_is_not_silently_mapped_to_e06_demo(self):
        from src.inference import weights_manifest

        old_alias = Path("weights/goggles-yolo11n-cls-course300.pt")
        self.assertFalse(old_alias.exists())
        self.assertIsNone(weights_manifest.classify_weight_path(old_alias, "classifier"))
        self.assertNotEqual(yolo.CLASSIFIER_SHA, weights_manifest.PREVIOUS_DEFAULT_CLASSIFIER_SHA)
        # The archived course300 classifier must not be accepted as the active demo default.
        with self.assertRaisesRegex(ValueError, "Expected an existing local YOLO weight file"):
            yolo.create_inference_pipeline("cpu", classifier_weights=old_alias)
        # Default entry loads the fixed E06 demo digest; the offline course300 digest is
        # unknown to metadata on the default path and cannot be silently selected.
        model = yolo.create_inference_pipeline("cpu")
        self.assertEqual(model.classifier_digest, yolo.CLASSIFIER_SHA)
        self.assertEqual(model.runtime_info()["model_version"], "course1000-e06-seed123-demo")
        self.assertEqual(
            weights_manifest.classifier_metadata(weights_manifest.PREVIOUS_DEFAULT_CLASSIFIER_SHA),
            {"model_version": "unregistered", "training_dataset": "unregistered"},
        )

    def test_runtime_thread_configuration_defaults_and_env_override(self):
        import os

        self.assertEqual(yolo.DEFAULT_CV_THREADS, 8)
        self.assertEqual(yolo.DEFAULT_TORCH_THREADS, 2)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(yolo._configured_thread_count("GOGGLES_CV_THREADS", yolo.DEFAULT_CV_THREADS), 8)
            self.assertEqual(
                yolo._configured_thread_count("GOGGLES_TORCH_THREADS", yolo.DEFAULT_TORCH_THREADS), 2
            )
        cases = (
            ("GOGGLES_CV_THREADS", "4", 4),
            ("GOGGLES_CV_THREADS", "0", 1),
            ("GOGGLES_CV_THREADS", "-3", 1),
            ("GOGGLES_CV_THREADS", "999", 64),
            ("GOGGLES_CV_THREADS", "not-an-int", 8),
            ("GOGGLES_TORCH_THREADS", "8", 8),
            ("GOGGLES_TORCH_THREADS", "0", 1),
            ("GOGGLES_TORCH_THREADS", "bad", 2),
        )
        for name, raw, expected in cases:
            with self.subTest(name=name, raw=raw), patch.dict(os.environ, {name: raw}):
                default = 8 if name == "GOGGLES_CV_THREADS" else 2
                self.assertEqual(yolo._configured_thread_count(name, default), expected)
        fake_torch = SimpleNamespace(set_num_threads=Mock())
        with patch.dict(os.environ, {"GOGGLES_TORCH_THREADS": "5"}), patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "ultralytics": SimpleNamespace(
                    YOLO=Mock(return_value=SimpleNamespace(names={0: "wearing", 1: "not_wearing"}))
                ),
            },
        ), patch.object(yolo, "local_caches", return_value=None):
            model = self.model
            model.classifier = None
            model._load_classifier()
        fake_torch.set_num_threads.assert_called_once_with(5)

    def test_default_factory_fails_closed_when_manifest_missing_or_drifted(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        manifest_file = root / "weights" / "manifest.json"
        manifest_file.parent.mkdir(parents=True)
        with patch("src.inference.weights_manifest.manifest_path", return_value=manifest_file):
            with self.assertRaisesRegex(ValueError, "Weights manifest not found"):
                yolo.create_inference_pipeline("cpu")
            manifest_file.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid weights manifest JSON"):
                yolo.create_inference_pipeline("cpu")
            payload = json.loads(project_path("weights/manifest.json").read_text(encoding="utf-8"))
            payload["weights"][0]["sha256"] = "0" * 64
            manifest_file.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 drift"):
                yolo.create_inference_pipeline("cpu")

    def test_explicit_custom_weights_stay_unregistered(self):
        info = self.model.runtime_info()
        self.assertEqual(
            info,
            {
                "model_version": "unregistered",
                "training_dataset": "unregistered",
                "device": self.model.device,
                "status": "standby",
            },
        )
        serialized = json.dumps(info)
        self.assertNotIn(str(self.model.face_weights.parent), serialized)
        self.assertNotIn(".pt", serialized)
        self.assertNotIn(".onnx", serialized)

    def test_predict_applies_reverse_veto_and_preserves_face_box(self):
        self.prediction[0, :, 0] = [320, 320, 160, 120, .95]
        self.set_scores(.22, .78)
        self.set_reverse_scores(.7, .9)
        result = self.model.predict(self.image, include_face_box=True)
        self.assertEqual(result["label"], "not_wearing_goggles")
        self.assertEqual(result["reason"], "ordinary_eyewear_veto")
        self.assertEqual(result["face_box"], (120, 50, 200, 110))
        self.model.reverse_model[0].predict.assert_called_once()

    def set_scores(self, not_wearing, wearing, top1=1):
        scores = SimpleNamespace(data=[not_wearing, wearing], top1=top1)
        self.model.classifier.predict.return_value = [
            SimpleNamespace(names={0: "not_wearing", 1: "wearing"}, probs=scores)
        ]

    def test_face_boxes_use_letterbox_coordinates_size_filter_and_nms(self):
        frame = np.zeros((160, 320, 3), np.uint8)
        self.prediction[0, :, 0] = [320, 320, 160, 120, .95]
        self.prediction[0, :, 1] = [322, 320, 160, 120, .85]
        self.prediction[0, :, 2] = [120, 320, 20, 24, .97]
        self.prediction[0, :, 3] = [540, 320, 80, 80, .44]
        self.assertEqual(yolo.locate_faces(frame, self.network), [(120, 50, 200, 110)])
        self.assertEqual(self.network.setInput.call_args.args[0].shape, (1, 3, 640, 640))

    def test_training_keeps_nms_scores_and_inference_ignores_collapsed_boxes(self):
        frame = np.zeros((160, 320, 3), np.uint8)
        self.prediction[0, :, 0] = [320, 320, 160, 120, 0.875]
        self.prediction[0, :, 1] = [322, 320, 160, 120, 0.75]
        self.prediction[0, :, 2] = [0, 320, 160, 120, 0.625]
        self.prediction[0, :, 3] = [-19.5, 320, 40, 80, 0.5]
        detector = Face.__new__(Face)
        detector.net = self.network
        expected = [(120, 50, 200, 110), (0, 50, 40, 110)]
        self.assertEqual(detector.boxes(frame), [
            (expected[0], 0.875),
            (expected[1], 0.625),
            ((0, 60, 0, 100), 0.5),
        ])
        self.assertEqual(yolo.locate_faces(frame, self.network), expected)

    def test_rejects_an_unexpected_detector_output_shape(self):
        self.network.forward.return_value = np.zeros((1, 4, 8400), np.float32)
        with self.assertRaisesRegex(RuntimeError, 'Unexpected YOLO face output shape'):
            self.model.predict(self.image)

    def test_zero_or_multiple_faces_skip_classifier(self):
        for multiple in (False, True):
            with self.subTest(multiple=multiple):
                if multiple:
                    self.prediction[0, :, 0] = [240, 320, 112, 112, .90]
                    self.prediction[0, :, 1] = [480, 320, 112, 112, .90]
                result = self.model.predict(self.image)
                self.assertEqual(result["label"], yolo.UNKNOWN)
                self.assertEqual(result["reason"], "multiple_faces" if multiple else "no_reliable_face")
                self.assertEqual(result["device"], "cpu")
                self.assertNotIn("probabilities", result)
                self.model.classifier.predict.assert_not_called()

    def test_single_face_crops_before_classifier_and_keeps_response_metadata(self):
        self.prediction[0, :, 0] = [320, 320, 160, 120, .95]
        self.set_scores(.3, .7)
        result = self.model.predict(self.image)
        self.assertEqual(result["label"], "wearing_goggles")
        self.assertEqual(result["reason"], "yolo_classified")
        self.assertEqual(result["device"], "cuda:0")
        self.assertEqual(result["image_size"], {"width": 320, "height": 160})
        self.assertEqual(result["source_sha256"], hashlib.sha256(self.image).hexdigest())
        self.assertEqual(result["face_weights_sha256"], hashlib.sha256(b"test face").hexdigest())
        self.assertEqual(result["weights_sha256"], hashlib.sha256(b"test classifier").hexdigest())
        args, kwargs = self.model.classifier.predict.call_args
        self.assertEqual(args[0].shape, (224, 224, 3))
        np.testing.assert_array_equal(args[0][112, 112], [128, 128, 128])
        self.assertEqual(kwargs, {"device": "cuda:0", "verbose": False})

    def test_class_specific_thresholds_and_invalid_scores_keep_distinct_behavior(self):
        self.prediction[0, :, 0] = [320, 320, 160, 120, .95]
        self.set_scores(.30, .70)
        decided = self.model.predict(self.image)
        self.assertEqual((decided["label"], decided["reason"]), ("wearing_goggles", "yolo_classified"))
        self.set_scores(.31, .69)
        uncertain_wearing = self.model.predict(self.image)
        self.assertEqual(
            (uncertain_wearing["label"], uncertain_wearing["reason"]),
            (yolo.UNKNOWN, "yolo_low_confidence"),
        )
        self.assertEqual(
            uncertain_wearing["probabilities"], {"not_wearing_goggles": .31, "wearing_goggles": .69}
        )
        self.set_scores(.51, .49, top1=0)
        decided_negative = self.model.predict(self.image)
        self.assertEqual(
            (decided_negative["label"], decided_negative["reason"]),
            ("not_wearing_goggles", "yolo_classified"),
        )
        self.set_scores(.45, .45)
        result = self.model.predict(self.image)
        self.assertEqual((result["label"], result["reason"]), (yolo.UNKNOWN, "yolo_low_confidence"))
        self.assertEqual(result["probabilities"], {"not_wearing_goggles": .45, "wearing_goggles": .45})
        self.set_scores(float("nan"), .69)
        with self.assertRaisesRegex(RuntimeError, 'YOLO classifier returned invalid scores'):
            self.model.predict(self.image)

    def test_wraps_opencv_errors(self):
        self.network.forward.side_effect = cv2.error("test")
        with self.assertRaisesRegex(RuntimeError, "YOLO inference failed:"):
            self.model.predict(self.image)

    def test_lazy_face_loader_checks_digest_and_caches_once(self):
        self.model.face = None
        with patch.object(cv2.dnn, "readNetFromONNX", return_value=self.network) as load:
            self.model.predict(self.image)
            self.model.predict(self.image)
            load.assert_called_once()
        self.model.face = None
        self.model.face_weights.write_bytes(b"modified")
        with self.assertRaisesRegex(RuntimeError, "face weights changed"):
            self.model.predict(self.image)


class GogglesRotationFastPathTests(unittest.TestCase):
    def test_soft_focus_retry_runs_once_and_maps_to_original_frame(self):
        image = np.zeros((100, 100, 3), np.uint8)
        proposal = (30, 30, 70, 70)
        with patch.object(rotation, "locate_faces", return_value=[(20, 20, 60, 60)]) as detect:
            result = rotation.soft_focus_result(image, [proposal], Mock())
            detect.assert_called_once()
        self.assertEqual(result, (proposal, False))

    def test_soft_focus_conflicts_block_rotation_but_misses_allow_it(self):
        first = (10, 10, 30, 30)
        second = (60, 60, 80, 80)
        frame = np.zeros((100, 100, 3), np.uint8)
        # The second proposal's crop starts at (50, 50), so its local box equals first.
        trials = [
            ([], [], True),
            ([first], [[(0, 0, 5, 5)]], True),
            ([first], [[first, (0, 0, 5, 5)]], False),
            ([first, second], [[first], [first]], False),
        ]
        for boxes, detections, should_rotate in trials:
            with (
                self.subTest(boxes=boxes, detections=detections),
                patch.object(rotation, "detect_faces", return_value=([], None)),
                patch.object(rotation, "proposals", return_value=boxes),
                patch.object(rotation, "locate_faces", side_effect=detections),
                patch.object(rotation, "rotation", return_value=(None, [])) as rotate,
            ):
                result, primary = rotation.retry_frame(frame, Mock(), Mock())
                self.assertEqual(result["reason"], "no_reliable_face")
                self.assertIsNone(primary)
                self.assertEqual(rotate.called, should_rotate)

    def test_rotated_narrow_patch_uses_upper_sixty_percent_of_face(self):
        frame = np.random.default_rng(42).integers(0, 256, (120, 120, 3), dtype=np.uint8)
        actual = rotation._narrow_patch(frame, (5, 10, 105, 110))
        expected = yolo.square_pad_resize(frame[10:70, :118])
        np.testing.assert_array_equal(actual, expected)

    def test_rotated_confirmation_uses_all_four_scores_and_only_one_primary_crop(self):
        image = np.zeros((300, 300, 3), np.uint8)
        box = (50, 50, 250, 250)
        aligned = [(image, box), (image, box)]
        for last, expected in [(0.69, rotation.UNKNOWN), (0.70, rotation.WEARING)]:
            initial = {"label": rotation.UNKNOWN, "reason": "yolo_low_confidence"}
            scores = [{"probabilities": {rotation.WEARING: s}} for s in (0.9, 0.8, 0.9, last)]
            classify = Mock(side_effect=[initial, *scores])
            with (
                self.subTest(last=last),
                patch.object(rotation, "detect_faces", return_value=([], None)),
                patch.object(rotation, "proposals", return_value=[]),
                patch.object(rotation, "rotation", return_value=(box, aligned)),
            ):
                result, primary = rotation.retry_frame(image, Mock(), classify)
                self.assertEqual(result["label"], expected)
                self.assertEqual(classify.call_count, 5)
                self.assertIs(primary[0], image)
                self.assertEqual(primary[1], box)
                self.assertIs(primary[2], classify.call_args_list[0].args[0])

    def test_rotation_consensus_rejects_multiple_faces_or_disagreeing_views(self):
        left = (10, 10, 30, 30)
        right = (60, 60, 80, 80)
        frame = np.zeros((100, 100, 3), np.uint8)
        raw = np.ones((1, 5, 1), np.float32)
        identity = np.eye(2, 3)
        with (
            patch.object(rotation, "_rotate", return_value=(frame, identity)),
            patch.object(rotation, "detect_faces") as detect,
            patch.object(rotation, "view", return_value=[]) as view,
        ):
            detect.side_effect = [([left], raw), ([right], raw)]
            self.assertEqual(rotation.rotation(frame, Mock()), (None, []))
            view.assert_not_called()
            detect.side_effect = [([left], raw), ([left, right], raw)]
            self.assertEqual(rotation.rotation(frame, Mock()), (None, []))
            self.assertEqual([call.args[2] for call in view.call_args_list], [-60, -40, -20, 20, 40, 60])
            detect.side_effect = [([left], raw), ([], raw)]
            self.assertEqual(rotation.rotation(frame, Mock())[0], left)

    def test_rotation_view_maps_box_back_to_original_frame(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        with patch.object(rotation, "locate_faces", return_value=[(20, 10, 40, 30)]):
            candidates = rotation.view(frame, frame, 90, Mock())
        self.assertEqual(len(candidates), 1)
        np.testing.assert_allclose(candidates[0]["mapped"], (70, 20, 90, 40), atol=1, rtol=0)
        np.testing.assert_allclose(candidates[0]["center"], (80, 30), atol=1e-4, rtol=0)


class GogglesCropParityTests(unittest.TestCase):
    def test_training_and_inference_use_identical_face_crop_pixels(self):
        frame = np.random.default_rng(21).integers(0, 256, (307, 499, 3), dtype=np.uint8)
        for box in ((0, 0, 70, 100), (88, 54, 415, 291), (412, 220, 499, 307)):
            with self.subTest(box=box):
                expected = yolo.crop_eye_region(frame, box)
                self.assertEqual(expected.shape, (224, 224, 3))
                np.testing.assert_array_equal(training_crop(frame, box, face=True), expected)


class GogglesReverseTests(unittest.TestCase):
    def test_load_reverse_keeps_reverse_sha_patch_and_checks_manifest(self):
        from src.inference import goggles_reverse
        from src.inference import weights_manifest

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        temporary_reverse = Path(temporary.name) / "reverse.pt"
        temporary_reverse.write_bytes(b"reverse-test-bytes")
        digest = hashlib.sha256(b"reverse-test-bytes").hexdigest()
        fake_model = SimpleNamespace(names={0: "other_eyewear", 1: "other"})
        fake_modules = {"ultralytics": SimpleNamespace(YOLO=Mock(return_value=fake_model))}
        owner = SimpleNamespace(reverse_model=None, reverse_weights=temporary_reverse)
        with (
            patch("src.inference.goggles_reverse.REVERSE_SHA", digest),
            patch.dict(sys.modules, fake_modules),
            patch.object(goggles_reverse, "local_caches", return_value=None),
        ):
            model, index = goggles_reverse.load_reverse(owner)
        self.assertIs(model, fake_model)
        self.assertEqual(index, 0)
        self.assertEqual(owner.reverse_model, (fake_model, 0))

        production_reverse = project_path("weights/reverse.pt")
        bad_manifest_owner = SimpleNamespace(reverse_model=None, reverse_weights=production_reverse)
        with (
            patch.dict(sys.modules, fake_modules),
            patch.object(goggles_reverse, "local_caches", return_value=None),
            patch.object(weights_manifest, "production_sha256", return_value="0" * 64),
        ):
            with self.assertRaisesRegex(RuntimeError, "do not match the weights manifest"):
                goggles_reverse.load_reverse(bad_manifest_owner)
        drifted_owner = SimpleNamespace(reverse_model=None, reverse_weights=production_reverse)
        with (
            patch.dict(sys.modules, fake_modules),
            patch.object(goggles_reverse, "local_caches", return_value=None),
            patch.object(weights_manifest, "production_sha256", side_effect=ValueError("drift")),
        ):
            with self.assertRaisesRegex(RuntimeError, "manifest validation failed"):
                goggles_reverse.load_reverse(drifted_owner)
        good_owner = SimpleNamespace(reverse_model=None, reverse_weights=production_reverse)
        with (
            patch.dict(sys.modules, fake_modules),
            patch.object(goggles_reverse, "local_caches", return_value=None),
        ):
            model, index = goggles_reverse.load_reverse(good_owner)
        self.assertIs(model, fake_model)
        self.assertEqual(index, 0)

    def test_evidence_requires_two_valid_scores(self):
        from src.inference.goggles_reverse import has_reverse_evidence

        self.assertTrue(has_reverse_evidence([0.70, 0.91]))
        for scores in ([0.91], [0.91, 0.69], [0.91, float("nan")], [0.91, 1.01]):
            with self.subTest(scores=scores):
                self.assertFalse(has_reverse_evidence(scores))

    def test_reverse_only_on_reliable_face_and_eligible_verdict(self):
        from src.inference import goggles_reverse

        owner = object.__new__(yolo.GogglesYoloClassifier)
        owner.reverse_weights = Path("fake.pt")
        owner.device = "cpu"
        owner.face = Mock()
        owner.classify = Mock()
        frame = np.zeros((48, 48, 3), np.uint8)
        hit = (4, 3, 39, 36)
        for label, found, should_veto in (
            (yolo.LABELS["wearing"], True, True),
            (yolo.UNKNOWN, True, True),
            (yolo.LABELS["not_wearing"], True, False),
            (yolo.UNKNOWN, False, False),
        ):
            primary = (frame, hit, frame) if found else None
            retry = ({"label": label}, primary)
            negative = {"label": yolo.LABELS["not_wearing"], "reason": "ordinary_eyewear_veto"}
            with patch.object(rotation, "retry_frame", return_value=retry), patch.object(
                goggles_reverse, "apply_reverse", return_value=negative
            ) as apply:
                outcome, _ = owner._predict_frame(frame)
                self.assertEqual(apply.call_count, int(should_veto))
                self.assertEqual(outcome, negative if should_veto else {"label": label})

    def test_gate_rejection_is_not_reinterpreted_by_reverse(self):
        from src.inference import goggles_reverse

        owner = object.__new__(yolo.GogglesYoloClassifier)
        owner.reverse_weights = Path("fake.pt")
        owner.device = "cpu"
        owner.face = Mock()
        owner.classify = Mock()
        frame = np.zeros((48, 48, 3), np.uint8)
        primary = (frame, (4, 3, 39, 36), frame)
        gated = {"label": yolo.UNKNOWN, "reason": "eye_occluded"}
        with patch.object(rotation, "retry_frame", return_value=(gated, primary)), patch.object(
            goggles_reverse, "apply_reverse"
        ) as apply:
            outcome, _ = owner._predict_frame(frame)
        apply.assert_not_called()
        self.assertEqual(outcome, gated)
