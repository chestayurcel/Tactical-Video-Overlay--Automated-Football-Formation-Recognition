"""Synthetic regression tests. No videos, weights, or private files are required."""

import unittest

from ar_taktik import TemporalMemory, timeout_frames
from evaluate_formation import WINDOW_TRANSISI, dekat, replay_candidates
from replay_esm import display_events, score, verify


A, B = (4, 3, 3), (4, 4, 2)


class JournalReplayTests(unittest.TestCase):
    def test_timeout_boundary_and_reacceptance(self):
        for fps, limit in [(30, 120), (25, 100)]:
            self.assertEqual(timeout_frames(fps), limit)
            m = TemporalMemory(limit)
            self.assertEqual(m.update(None, 0), "init")
            self.assertEqual(m.update(A, 10), "update")
            for _ in range(limit - 1):
                self.assertEqual(m.update(None, 9), "latch")
                self.assertEqual(m.label, A)
            self.assertEqual(m.update(None, 9), "unknown")
            self.assertIsNone(m.label)
            self.assertEqual(m.update(A, 10), "update")
            self.assertEqual(m.tau, 0)
        self.assertEqual(WINDOW_TRANSISI, 150)

    def test_same_valid_label_resets_counter(self):
        m = TemporalMemory(2)
        m.update(A, 10)
        m.update(None, 8)
        self.assertEqual(m.update(A, 10), "hold")
        self.assertEqual(m.tau, 0)
        self.assertEqual(m.update(B, 9), "latch")
        self.assertEqual(m.label, A)

    def test_independent_teams_and_replays(self):
        data = {(2, 0): (8, None), (1, 0): (10, A), (1, 1): (10, B), (2, 1): (10, (2, 4, 4))}
        self.assertEqual(replay_candidates(data, 25, 4)[0][2, 0], A)
        self.assertEqual(replay_candidates(data, 25, 4)[0][2, 1], B)
        for s in (0, 1):
            labels, _ = replay_candidates(data, 1, s)
            self.assertIsNone(labels[2, 0])
            self.assertIsNone(labels[2, 1])

    def test_invalid_frame_rate(self):
        for fps in (float("nan"), float("inf"), 0, -1):
            with self.assertRaises(ValueError):
                timeout_frames(fps)

    def test_tolerance_requires_ten_and_includes_exact(self):
        self.assertTrue(dekat(A, A))
        self.assertTrue(dekat(A, (3, 3, 4)))
        for invalid in (None, (3, 3, 2), (5, 3, 4), (2, 3, 5), (4, 6), (-1, 4, 7)):
            self.assertFalse(dekat(A, invalid))

    def test_display_changes_include_interior_frames(self):
        gt = {(1, 0): A, (5, 0): A, (6, 0): None, (7, 0): A}
        labels = {(i, 0): p for i, p in enumerate([A, None, B, A, A, None, B], 1)}
        metrics, visible, switched = display_events(gt, labels)
        self.assertEqual(visible, {(4, 0), (5, 0)})
        self.assertEqual(switched, {(4, 0)})
        self.assertEqual(metrics["label_appearances"], 1)
        self.assertEqual(metrics["label_disappearances"], 1)
        self.assertEqual(metrics["ulcr_per_100_steps"], 75)

    def test_stale_history_survives_gap_but_is_team_specific(self):
        gt = {(1, 0): A, (2, 0): None, (3, 0): B, (3, 1): B}
        pred = dict.fromkeys(gt, A)
        scores, _, _, stale, near = score(gt, pred, dict.fromkeys(gt, "hold"))
        self.assertEqual(stale, {(3, 0)})
        self.assertTrue(stale <= near)
        self.assertEqual(scores["stale_from_current_candidate"], 1)
        self.assertEqual(scores["stale_in_latch"], 0)

    def test_undefined_conditional_accuracy_when_nothing_displayed(self):
        m, *_ = score({(1, 0): A}, {(1, 0): None}, {})
        self.assertEqual(m["exact_among_covered_pct"], "")
        self.assertEqual(m["coverage_pct"], 0)

    def test_summary_mismatch_or_duplicate_is_rejected(self):
        row = {"mode": "memory", "covered": "3"}
        for reference in [[], [row, row], [dict(row, covered="2")]]:
            with self.assertRaises(ValueError):
                verify(reference, [{"mode": "memory", "covered": 3}], ["mode"])


if __name__ == "__main__":
    unittest.main()
