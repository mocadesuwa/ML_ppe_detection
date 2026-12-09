"""Protect the public two-stage YOLO inference contract without model files."""
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from src.inference import goggles_yolo as yolo
from src.inference import goggles_rotation as rotation
from scripts.goggles_training import crop as training_crop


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
        with patch.object(yolo, "project_path", return_value=reverse), patch(
            "src.inference.goggles_reverse.REVERSE_SHA", hashlib.sha256(b"test reverse").hexdigest()
        ):
            self.model = yolo.create_inference_pipeline("cpu", face_weights=face, classifier_weights=classifier)
        self.model.reverse_model = Mock(), 0
        self.set_reverse_scores(.1, .1)
        self.network = Mock()
        self.prediction = np.zeros((1, 5, 8400), np.float32)
        self.network.forward.return_value = self.prediction
        self.model.face = self.network
        self.model.classifier = Mock()
        self.model.device = "cuda:0"  # Eager gate results still report CPU.
        image = io.BytesIO()
        Image.new("RGB", (320, 160), (3, 7, 11)).save(image, format="PNG")
        self.image = image.getvalue()

    def set_reverse_scores(self, *scores):
        self.model.reverse_model[0].predict.return_value = [
            SimpleNamespace(probs=SimpleNamespace(data=[score])) for score in scores
        ]

    def test_factory_rejects_missing_or_mismatched_reverse_weights(self):
        reverse = self.model.reverse_weights
        for path in (reverse.with_name("missing.pt"), reverse):
            with self.subTest(path=path), patch.object(yolo, "project_path", return_value=path):
                with self.assertRaisesRegex(ValueError, "Missing or invalid reverse eyewear weights"):
                    yolo.create_inference_pipeline(
                        "cpu", face_weights=self.model.face_weights,
                        classifier_weights=self.model.classifier_weights,
                    )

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
        np.testing.assert_array_equal(args[0][112, 112], [11, 7, 3])
        self.assertEqual(kwargs, {"device": "cuda:0", "verbose": False})

    def test_low_confidence_and_invalid_scores_keep_their_distinct_behavior(self):
        self.prediction[0, :, 0] = [320, 320, 160, 120, .95]
        self.set_scores(.31, .69)
        result = self.model.predict(self.image)
        self.assertEqual((result["label"], result["reason"]), (yolo.UNKNOWN, "yolo_low_confidence"))
        self.assertEqual(result["probabilities"], {"not_wearing_goggles": .31, "wearing_goggles": .69})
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
        tap = SimpleNamespace(raw=np.zeros((1, 5, 8400), np.float32))
        with patch.object(rotation, "locate_faces", return_value=[(20, 20, 60, 60)]) as detect:
            rows = rotation.soft_focus_trials(image, [(proposal, .3)], tap)
            detect.assert_called_once()
        self.assertEqual(rows, [{"proposal": proposal, "soft_focus": [proposal]}])
        self.assertEqual(rotation.choose(rows, "soft_focus"), proposal)
        self.assertFalse(rotation.soft_conflict({"trials": rows}))


    def test_rotation_consensus_rejects_multiple_faces_or_disagreeing_views(self):
        left = (10, 10, 30, 30)
        right = (60, 60, 80, 80)
        first = {"faces": [left], "mapped": left, "center": (20, 20), "score": .8}
        second = {"faces": [right], "mapped": right, "center": (70, 70), "score": .9}
        self.assertEqual(rotation.consensus([first, second], 100, 100),
                         (None, "rotated_centers_disagree"))
        self.assertEqual(rotation.consensus([first, {"faces": [left, right]}], 100, 100),
                         (None, "multiple_rotated_faces"))
        self.assertEqual(rotation.consensus([first], 100, 100), (first, "rotated_face"))

    def test_rotation_view_maps_box_back_to_original_frame(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        with patch.object(rotation, "locate_faces", return_value=[(20, 10, 40, 30)]):
            _, candidates = rotation.view(frame, 90, Mock())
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
            def retry(frame, network, classify, device, *, on_crop):
                if found:
                    on_crop(frame, hit, frame)
                return {"label": label}, "cpu"

            negative = {"label": yolo.LABELS["not_wearing"], "reason": "ordinary_eyewear_veto"}
            with patch.object(rotation, "retry_frame", side_effect=retry), patch.object(
                goggles_reverse, "apply_reverse", return_value=negative
            ) as apply:
                outcome, _ = owner._predict_frame(frame)
                self.assertEqual(apply.call_count, int(should_veto))
                self.assertEqual(outcome, negative if should_veto else {"label": label})
