"""Protect the historical test helpers without invoking a model or training."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import goggles_training as training
from scripts import ppe_two_stage_yolo as legacy


class PPELegacyCompatibilityTests(unittest.TestCase):
    def test_legacy_device_override_is_local_and_keeps_explicit_device(self):
        with patch.object(legacy, "DEVICE", "cpu"), patch.object(training, "train") as train:
            legacy.train("data", 2, "smoke")
            self.assertEqual(train.call_args.kwargs["device"], "cpu")
            legacy.train("data", 2, "smoke", device=0)
            self.assertEqual(train.call_args.kwargs["device"], 0)
            self.assertEqual(train.call_args.kwargs["initial"], legacy.WORK / "yolo11n-cls.pt")

    def test_historical_infer_retains_no_veto_output(self):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        box = (15, 15, 65, 65)
        detector = Mock()
        model = Mock()
        model.predict.return_value = [
            SimpleNamespace(probs=SimpleNamespace(top1conf=0.91, top1=0), names={0: "wearing"})
        ]
        detector.boxes.return_value = [(box, 0.8)]
        self.assertEqual(legacy.infer(detector, model, frame, device="cpu"),
                         ("wearing", 0.91, box, "classified"))
        self.assertEqual(model.predict.call_args.kwargs["device"], "cpu")
        detector.boxes.return_value = []
        self.assertEqual(legacy.infer(detector, model, frame), ("unknown", None, None, "no_face"))
        self.assertEqual(model.predict.call_count, 1)
        self.assertFalse(hasattr(training, "infer"))
        self.assertFalse(hasattr(training, "classify"))

    def test_legacy_path_loader_used_by_archived_scripts_still_works(self):
        path = Path(legacy.__file__)
        spec = importlib.util.spec_from_file_location("older_experiment_loader", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIs(module.Face, training.Face)
        self.assertTrue(callable(module.infer))
        self.assertEqual(module.ROOT, legacy.ROOT)
