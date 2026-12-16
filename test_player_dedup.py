import unittest

import numpy as np

from player_dedup import keep_player_detections


class PlayerDedupTests(unittest.TestCase):
    def test_suppresses_shifted_copies_of_the_same_player(self):
        # Three detections of white #9 in the SNGS-188 diagnostic frame.
        boxes = np.array([[242.0, 696.2, 265.8, 817.4],
                          [253.2, 695.6, 284.2, 806.0],
                          [246.3, 696.1, 276.2, 817.0]])
        keep = keep_player_detections(boxes, np.array([0.77, 0.76, 0.68]), np.ones(3, bool))
        np.testing.assert_array_equal(keep, [0])

    def test_keeps_two_overlapping_players_with_separated_feet(self):
        boxes = np.array([[100, 100, 135, 170], [105, 112, 140, 182]])
        keep = keep_player_detections(boxes, np.array([0.8, 0.7]), np.ones(2, bool))
        np.testing.assert_array_equal(keep, [0, 1])

    def test_preserves_other_classes_and_detector_order(self):
        boxes = np.array([[10, 10, 30, 90], [10, 10, 30, 90],
                          [90, 40, 110, 125], [10, 10, 30, 90]])
        keep = keep_player_detections(boxes, np.array([0.6, 0.9, 0.8, 0.95]),
                                      np.array([True, False, True, True]))
        np.testing.assert_array_equal(keep, [1, 2, 3])
