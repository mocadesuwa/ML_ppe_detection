"""Validity-governance gates, reason taxonomy and conflict invariants."""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.inference import goggles_reverse as reverse
from src.inference import goggles_rotation as rotation
from src.inference import goggles_validity as validity
from src.inference import goggles_yolo as yolo
from src.common import PathMappingError, resolve_data_path
from src.inference.yolo_labels import NOT_WEARING, UNKNOWN, WEARING


def valid_features(**overrides):
    features = {
        "box_w": 120.0,
        "box_h": 150.0,
        "box_min": 120.0,
        "box_w_ratio": 0.2,
        "box_h_ratio": 0.2,
        "box_area_ratio": 0.04,
        "box_aspect": 0.8,
        "box_center_x": 0.5,
        "box_center_y": 0.4,
        "val_mean": 0.55,
        "val_std": 0.2,
        "sat_mean": 0.3,
        "colorfulness": 40.0,
        "ctx_sat": 0.4,
        "skin_ratio": 0.7,
        "gray_frac": 0.05,
        "hist_entropy": 5.3,
        "edge_density": 0.12,
        "weak_grad_ratio": 0.15,
        "strong_grad_ratio": 0.1,
        "sym_corr": 0.3,
        "lr_bright_ratio": 0.9,
        "eye_dark_diff": 0.05,
    }
    features.update(overrides)
    return features


class ValidityGateTests(unittest.TestCase):
    REASONS = {
        validity.FACE_TOO_SMALL,
        validity.NON_REAL_PERSON,
        validity.LOW_QUALITY,
        validity.EYE_OCCLUDED,
    }

    def test_reason_constants_are_distinct_and_never_verdict_labels(self):
        self.assertEqual(len(self.REASONS), 4)
        self.assertNotIn(WEARING, self.REASONS)
        self.assertNotIn(NOT_WEARING, self.REASONS)

    def test_valid_face_passes_all_gates(self):
        self.assertIsNone(validity.assess_features(valid_features()))
        self.assertIsNone(validity.assess_features(valid_features(box_min=350.0), retried=True))

    def test_face_too_small_direct_and_retry_only(self):
        self.assertEqual(
            validity.assess_features(valid_features(box_min=31.0)), validity.FACE_TOO_SMALL
        )
        self.assertEqual(
            validity.assess_features(valid_features(box_min=119.0), retried=True),
            validity.FACE_TOO_SMALL,
        )
        self.assertIsNone(validity.assess_features(valid_features(box_min=32.0)))
        self.assertIsNone(validity.assess_features(valid_features(box_min=120.0), retried=True))
        # Retried normal faces just below the old over-broad 300 px cutoff stay valid.
        self.assertIsNone(
            validity.assess_features(valid_features(box_min=211.0, box_aspect=0.991), retried=True)
        )

    def test_non_real_person_rules_return_non_real_never_not_wearing(self):
        cases = {
            "pale_illustration": {"val_mean": 0.95},
            "saturated_object": {"skin_ratio": 0.3, "sat_mean": 0.6, "colorfulness": 80.0},
            "artwork_context": {"ctx_sat": 0.75, "sat_mean": 0.3, "skin_ratio": 0.7},
            "top_grayscale": {"box_center_y": 0.12, "gray_frac": 0.9},
            "top_low_skin": {"box_center_y": 0.12, "skin_ratio": 0.1, "sat_mean": 0.1},
            "top_wide": {"box_center_y": 0.12, "box_aspect": 0.95, "skin_ratio": 0.8},
            "high_edge_drawing": {
                "edge_density": 0.3, "skin_ratio": 0.7, "sat_mean": 0.3, "box_aspect": 0.95,
            },
            "gray_eye_asymmetry": {
                "eye_dark_diff": 0.6, "gray_frac": 0.85, "sym_corr": 0.05, "lr_bright_ratio": 0.8,
            },
            "dark_bust": {
                "box_center_y": 0.2, "val_mean": 0.2, "hist_entropy": 4.4, "sat_mean": 0.35,
            },
        }
        for name, overrides in cases.items():
            with self.subTest(name=name):
                reason = validity.assess_features(valid_features(**overrides))
                self.assertEqual(reason, validity.NON_REAL_PERSON)
                self.assertNotIn(reason, (WEARING, NOT_WEARING))

    def test_low_quality_and_tightened_eye_occlusion_gates(self):
        self.assertEqual(
            validity.assess_features(valid_features(weak_grad_ratio=0.45, strong_grad_ratio=0.25)),
            validity.LOW_QUALITY,
        )
        # High-precision grayscale profile: low symmetry plus luminance/edge cues.
        self.assertEqual(
            validity.assess_features(valid_features(
                gray_frac=0.9, sym_corr=-0.2, lr_bright_ratio=0.5, edge_density=0.13,
            )),
            validity.EYE_OCCLUDED,
        )
        # High-precision dark-eye profile: sufficiently large box plus asymmetric eyes
        # and a supporting grayscale/skin/saturation cue.
        self.assertEqual(
            validity.assess_features(valid_features(
                box_min=230.0, eye_dark_diff=0.47, lr_bright_ratio=0.5, skin_ratio=0.3,
            )),
            validity.EYE_OCCLUDED,
        )
        self.assertEqual(
            validity.assess_features(valid_features(
                box_min=230.0, eye_dark_diff=0.4, lr_bright_ratio=0.5, gray_frac=0.9,
            )),
            validity.EYE_OCCLUDED,
        )

    def test_tightened_eye_rules_do_not_hit_normal_real_faces(self):
        normal_cases = {
            "grayscale_portrait": {
                "gray_frac": 1.0, "sym_corr": -0.218, "lr_bright_ratio": 0.729,
                "edge_density": 0.028, "eye_dark_diff": 0.197,
            },
            "small_eye_asymmetry": {
                "box_min": 88.0, "box_aspect": 0.667, "eye_dark_diff": 0.577,
                "lr_bright_ratio": 0.375, "skin_ratio": 0.303, "sat_mean": 0.181,
            },
            "narrow_standing_face": {
                "box_aspect": 0.419, "eye_dark_diff": 0.912, "lr_bright_ratio": 0.933,
            },
            "forehead_eye_asymmetry": {
                "box_min": 140.0, "eye_dark_diff": 0.598, "lr_bright_ratio": 0.511,
                "skin_ratio": 0.811, "sat_mean": 0.461,
            },
        }
        for name, overrides in normal_cases.items():
            with self.subTest(name=name):
                self.assertIsNone(validity.assess_features(valid_features(**overrides)))

    def test_gate_order_makes_reasons_mutually_exclusive(self):
        # A tiny non-real face reports face_too_small first.
        reason = validity.assess_features(
            valid_features(box_min=10.0, val_mean=0.99, weak_grad_ratio=0.5, strong_grad_ratio=0.3),
            retried=True,
        )
        self.assertEqual(reason, validity.FACE_TOO_SMALL)
        # A non-real face also failing quality reports non_real_person, not low_quality.
        reason = validity.assess_features(
            valid_features(val_mean=0.99, weak_grad_ratio=0.5, strong_grad_ratio=0.3)
        )
        self.assertEqual(reason, validity.NON_REAL_PERSON)

    def test_retry_frame_rejects_non_real_without_classifier_and_hides_box(self):
        frame = np.zeros((300, 300, 3), np.uint8)
        raw = np.zeros((1, 5, 1), np.float32)
        classify = Mock()
        with (
            patch.object(rotation, "detect_faces", return_value=([(50, 50, 200, 200)], raw)),
            patch.object(rotation, "assess_face", return_value=validity.NON_REAL_PERSON),
        ):
            decision, capture = rotation.retry_frame(frame, Mock(), classify)
        self.assertEqual(decision, {"label": UNKNOWN, "reason": "non_real_person"})
        self.assertIsNone(capture)
        classify.assert_not_called()

    def test_retry_wide_false_face_box_is_non_real(self):
        reason = validity.assess_features(
            valid_features(box_min=261.0, box_aspect=1.073), retried=True
        )
        self.assertEqual(reason, validity.NON_REAL_PERSON)
        self.assertNotIn(reason, (WEARING, NOT_WEARING))
        self.assertIsNone(
            validity.assess_features(valid_features(box_min=261.0, box_aspect=1.04), retried=True)
        )

    def test_retry_frame_keeps_box_for_located_but_unreliable_face(self):
        frame = np.zeros((300, 300, 3), np.uint8)
        raw = np.zeros((1, 5, 1), np.float32)
        classify = Mock(return_value={
            "label": NOT_WEARING,
            "reason": "yolo_classified",
            "probabilities": {WEARING: .2, NOT_WEARING: .8},
        })
        with (
            patch.object(rotation, "detect_faces", return_value=([(50, 50, 200, 200)], raw)),
            patch.object(rotation, "assess_face", return_value=validity.EYE_OCCLUDED),
        ):
            decision, capture = rotation.retry_frame(frame, Mock(), classify)
        self.assertEqual((decision["label"], decision["reason"]), (UNKNOWN, "eye_occluded"))
        self.assertIsNotNone(capture)
        self.assertEqual(capture[1], (50, 50, 200, 200))
        classify.assert_called_once()

    def test_retry_frame_eye_occlusion_allows_clear_wearing_classification(self):
        frame = np.zeros((300, 300, 3), np.uint8)
        raw = np.zeros((1, 5, 1), np.float32)
        wearing = {
            "label": WEARING,
            "reason": "yolo_classified",
            "probabilities": {WEARING: .9, NOT_WEARING: .1},
        }
        classify = Mock(return_value=wearing)
        with (
            patch.object(rotation, "detect_faces", return_value=([(50, 50, 200, 200)], raw)),
            patch.object(rotation, "assess_face", return_value=validity.EYE_OCCLUDED),
        ):
            decision, capture = rotation.retry_frame(frame, Mock(), classify)
        self.assertEqual(decision, wearing)
        self.assertIsNotNone(capture)
        self.assertEqual(capture[1], (50, 50, 200, 200))
        classify.assert_called_once()


class ReverseVetoTests(unittest.TestCase):
    def setUp(self):
        self.owner = object.__new__(yolo.GogglesYoloClassifier)
        self.owner.reverse_weights = Path("fake.pt")
        self.model = Mock()
        self.owner.reverse_model = (self.model, 0)
        frame = np.zeros((80, 80, 3), np.uint8)
        self.capture = (frame, (10, 10, 60, 70), frame)

    def set_scores(self, *scores):
        self.model.predict.return_value = [
            SimpleNamespace(probs=SimpleNamespace(data=[score])) for score in scores
        ]

    def test_reverse_evidence_restores_explicit_not_wearing_veto(self):
        self.set_scores(0.8, 0.9)
        probabilities = {WEARING: 0.74, NOT_WEARING: 0.26}
        result = {"label": WEARING, "reason": "yolo_classified", "probabilities": probabilities}
        outcome = reverse.apply_reverse(self.owner, result, self.capture)
        self.assertEqual(outcome["label"], NOT_WEARING)
        self.assertEqual(outcome["reason"], "ordinary_eyewear_veto")

        result = {"label": UNKNOWN, "reason": "yolo_low_confidence", "probabilities": probabilities}
        outcome = reverse.apply_reverse(self.owner, result, self.capture)
        self.assertEqual(
            (outcome["label"], outcome["reason"]), (NOT_WEARING, "ordinary_eyewear_veto")
        )

    def test_very_strong_wearing_is_protected_from_reverse_veto(self):
        self.set_scores(0.9, 0.95)
        probabilities = {WEARING: 0.999, NOT_WEARING: 0.001}
        result = {"label": WEARING, "reason": "yolo_classified", "probabilities": probabilities}
        outcome = reverse.apply_reverse(self.owner, result, self.capture)
        self.assertIs(outcome, result)
        self.assertEqual(outcome["label"], WEARING)

    def test_clear_wearing_at_protection_threshold_is_protected_from_reverse_veto(self):
        self.set_scores(0.9, 0.95)
        threshold = reverse.STRONG_WEARING_PROTECTION
        protected = {
            "label": WEARING,
            "reason": "yolo_classified",
            "probabilities": {WEARING: threshold, NOT_WEARING: 1 - threshold},
        }
        outcome = reverse.apply_reverse(self.owner, protected, self.capture)
        self.assertIs(outcome, protected)
        below = {
            "label": WEARING,
            "reason": "yolo_classified",
            "probabilities": {WEARING: threshold - 0.001, NOT_WEARING: 1 - threshold + 0.001},
        }
        outcome = reverse.apply_reverse(self.owner, below, self.capture)
        self.assertEqual(
            (outcome["label"], outcome["reason"]), (NOT_WEARING, "ordinary_eyewear_veto")
        )

    def test_no_evidence_keeps_original_decision(self):
        self.set_scores(0.2, 0.4)
        result = {"label": WEARING, "reason": "yolo_classified", "probabilities": {WEARING: 0.8}}
        outcome = reverse.apply_reverse(self.owner, result, self.capture)
        self.assertIs(outcome, result)


class RealDevelopmentRegressionTests(unittest.TestCase):
    """Guard normal real faces that were over-rejected by M3's broad gates."""

    ROOT = Path(__file__).resolve().parents[1]
    # Same four real development faces as the pre-DS-REF-01 legacy paths:
    # processed course300 0688, and codebuddy1 0359/0365/0389, addressed
    # through the formal new-layout goggles view.
    SAMPLES = (
        (
            "dataset/goggles/val/wearing/"
            "ac6adf560000a6f7c2dfbf3bd2572044078f585c5fbc9029ed9a7230af5777c6.jpg",
            (274, 92, 485, 305),
            True,
        ),
        (
            "dataset/goggles/val/not_wearing/"
            "4fba4ed125ada5311f92887b396eca2521476961e6d7d66c1be1659e85be8911.jpg",
            (504, 374, 620, 651),
            False,
        ),
        (
            "dataset/goggles/val/not_wearing/"
            "431ac52c06f9d376c7e1c7c6eb7bdbb0b46d38f379b5a960a5c37d32281d10bd.jpg",
            (652, 261, 740, 393),
            False,
        ),
        (
            "dataset/goggles/val/not_wearing/"
            "e2dcf2009bb96e8d6a886959c05ddc32485079dc7f4579b41bd48c1ec0d54106.jpg",
            (333, 428, 678, 879),
            False,
        ),
    )

    def test_real_development_faces_still_pass_validity_gates(self):
        import cv2

        resolved: list[tuple[Path, tuple[int, int, int, int], bool, str]] = []
        missing: list[str] = []
        for relative, box, retried in self.SAMPLES:
            try:
                path = resolve_data_path(relative)
            except PathMappingError as error:
                missing.append(f"{relative} ({error})")
                continue
            if path.is_file():
                resolved.append((path, box, retried, relative))
            else:
                missing.append(relative)
        self.assertEqual(missing, [], f"Missing real development samples: {missing}")
        self.assertEqual(len(resolved), len(self.SAMPLES))
        executed = 0
        for path, box, retried, relative in resolved:
            with self.subTest(sample=relative):
                frame = cv2.imread(str(path))
                self.assertIsNotNone(frame)
                self.assertIsNone(validity.assess_face(frame, box, retried=retried))
                executed += 1
        self.assertEqual(executed, len(self.SAMPLES), "All 4 real development samples must execute")


if __name__ == "__main__":
    unittest.main()
