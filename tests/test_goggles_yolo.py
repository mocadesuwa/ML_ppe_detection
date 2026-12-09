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


class GogglesYoloTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        face, classifier = root / "face.onnx", root / "goggles.pt"
        face.write_bytes(b"test face")
        classifier.write_bytes(b"test classifier")
        self.model = yolo.GogglesYoloClassifier(face, classifier, "cpu")
        self.network = Mock()
        self.prediction = np.zeros((1, 5, 8400), np.float32)
        self.network.forward.return_value = self.prediction
        self.model.face = self.network
        self.model.classifier = Mock()
        self.model.device = "cuda:0"  # Eager gate results still report CPU.
        image = io.BytesIO()
        Image.new("RGB", (320, 160), (3, 7, 11)).save(image, format="PNG")
        self.image = image.getvalue()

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
    def test_diagnostics_free_retry_runs_only_soft_focus(self):
        image = np.zeros((100, 100, 3), np.uint8)
        proposal = (25, 25, 75, 75)
        tap = SimpleNamespace(raw=np.zeros((1, 5, 8400), np.float32))
        # All returned boxes are ROI-local. Diagnostic views may disagree with
        # the soft-focus result and must not affect the online choice.
        chosen = (20, 20, 65, 65)
        with patch.object(rotation, "locate_faces",
                          side_effect=[[], [(8, 8, 44, 44)], [chosen]]) as detect:
            diagnostic = rotation.trial(image, [(proposal, .3)], tap)
            self.assertEqual(detect.call_count, 3)
        with patch.object(rotation, "locate_faces", return_value=[chosen]) as detect:
            fast = rotation.trial(image, [(proposal, .3)], tap, diagnostics=False)
            self.assertEqual(detect.call_count, 1)
        self.assertEqual(rotation.choose(diagnostic, "soft_focus"),
                         rotation.choose(fast, "soft_focus"))
        self.assertEqual(rotation.soft_conflict({"trials": diagnostic}),
                         rotation.soft_conflict({"trials": fast}))
        self.assertNotIn("zoom", fast[0])
        self.assertNotIn("eye_bridge", fast[0])
