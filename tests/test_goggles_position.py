"""Regression cases for the goggles-to-eye position rule."""
import unittest
from unittest.mock import Mock, patch

from src.inference.predict_goggles_position import (
    NOT_WEARING,
    UNKNOWN,
    WEARING,
    decide_position,
    distance_to_box,
    predict,
)


class GogglesPositionTests(unittest.TestCase):
    def setUp(self):
        self.eyes = ((30, 45), (68, 55))
        self.over_eyes = (18, 37, 82, 65)
        self.on_forehead = (20, 16, 80, 40)

    def test_goggles_covering_both_eyes_and_forehead_have_different_labels(self):
        self.assertEqual(decide_position(self.eyes, [self.over_eyes], [])[0], WEARING)
        self.assertEqual(decide_position(self.eyes, [self.on_forehead], [])[0], NOT_WEARING)

    def test_one_eye_coverage_does_not_count_as_wearing_or_as_bare(self):
        one_eye = (20, 36, 47, 59)
        self.assertEqual(decide_position(self.eyes, [one_eye], [self.over_eyes])[0], UNKNOWN)

    def test_missing_goggles_is_negative_only_in_standalone_mode(self):
        self.assertEqual(decide_position(self.eyes, [], []), (NOT_WEARING, "no_goggles_detected"))
        self.assertEqual(decide_position(self.eyes, [], [self.over_eyes])[0], NOT_WEARING)
        self.assertEqual(
            decide_position(self.eyes, [], [], standalone=False),
            (UNKNOWN, "insufficient_eye_evidence"),
        )

    @patch("src.inference.predict_goggles_position.locate_face")
    def test_only_absent_faces_are_negative_in_standalone_mode(self, locate_face):
        image, face_detector, ppe_detector = Mock(), Mock(), Mock()
        for reason, expected in (
            ("no_reliable_face", NOT_WEARING),
            ("multiple_faces", UNKNOWN),
            ("unreliable_eye_positions", UNKNOWN),
        ):
            with self.subTest(reason=reason):
                locate_face.return_value = (None, reason)
                self.assertEqual(
                    predict(image, face_detector, ppe_detector),
                    {"label": expected, "reason": reason},
                )
                self.assertEqual(
                    predict(image, face_detector, ppe_detector, standalone=False),
                    {"label": UNKNOWN, "reason": reason},
                )
        ppe_detector.predict.assert_not_called()

    def test_distance_is_zero_on_the_box_and_uses_euclidean_distance_outside(self):
        self.assertEqual(distance_to_box(self.over_eyes, self.eyes[0]), 0)
        self.assertEqual(distance_to_box(self.over_eyes, (18, 37)), 0)
        self.assertEqual(distance_to_box(self.over_eyes, (15, 33)), 5)

    def test_conflicting_detections_are_rejected(self):
        self.assertEqual(decide_position(self.eyes, [self.over_eyes], [self.over_eyes])[0], UNKNOWN)

    def test_box_away_from_eye_region_does_not_count_as_forehead_goggles(self):
        unrelated = (75, 10, 98, 28)
        self.assertEqual(
            decide_position(self.eyes, [unrelated], []),
            (NOT_WEARING, "goggles_box_outside_both_eyes"),
        )
        self.assertEqual(decide_position(self.eyes, [unrelated], [], standalone=False)[0], UNKNOWN)

    def test_tilted_eye_line_does_not_treat_a_crossing_box_as_forehead_goggles(self):
        crosses_eye_line = (18, 15, 82, 44)
        self.assertEqual(
            decide_position(self.eyes, [crosses_eye_line], []),
            (NOT_WEARING, "goggles_box_outside_both_eyes"),
        )
