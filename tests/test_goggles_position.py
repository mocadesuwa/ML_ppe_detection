"""Regression cases for the goggles-to-eye position rule."""
import unittest

from src.inference.predict_goggles_position import NOT_WEARING, UNKNOWN, WEARING, decide_position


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

    def test_missing_goggles_detection_does_not_prove_bare_eyes(self):
        self.assertEqual(decide_position(self.eyes, [], [])[0], UNKNOWN)
        self.assertEqual(decide_position(self.eyes, [], [self.over_eyes])[0], NOT_WEARING)

    def test_conflicting_detections_are_rejected(self):
        self.assertEqual(decide_position(self.eyes, [self.over_eyes], [self.over_eyes])[0], UNKNOWN)

    def test_box_away_from_eye_region_does_not_count_as_forehead_goggles(self):
        unrelated = (75, 10, 98, 28)
        self.assertEqual(decide_position(self.eyes, [unrelated], [])[0], UNKNOWN)

    def test_tilted_eye_line_does_not_treat_a_crossing_box_as_forehead_goggles(self):
        crosses_eye_line = (18, 15, 82, 44)
        self.assertEqual(decide_position(self.eyes, [crosses_eye_line], [])[0], UNKNOWN)
