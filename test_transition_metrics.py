import unittest

from transition_metrics import bangun_jendela_transisi, evaluasi_transisi, evaluasi_stabilitas


A, B, C = (4, 3, 3), (5, 3, 2), (4, 4, 2)


def gt_tim(pasangan, team_id=0):
    return {(frame, team_id): label for frame, label in pasangan}


class TransitionMetricsTests(unittest.TestCase):
    def test_same_label_sample_does_not_end_window(self):
        gt = gt_tim([(1, A), (5, B), (9, B), (13, B), (30, B), (40, C)])
        windows, excluded = bangun_jendela_transisi(gt, 40)
        result = evaluasi_transisi({(25, 0): B}, windows)
        self.assertEqual(windows[0]['frame_akhir_jendela'], 39)
        self.assertEqual(result['rincian'][0]['delay_frame'], 20)
        self.assertEqual(result['TDR_%'], 50.0)
        self.assertEqual(result['delay_rata2_frame'], 20.0)
        self.assertEqual(excluded, [])

    def test_next_transition_frame_is_excluded_from_previous_window(self):
        gt = gt_tim([(1, A), (5, B), (9, B), (13, C), (17, C)])
        windows, _ = bangun_jendela_transisi(gt, 17)
        result = evaluasi_transisi({(13, 0): B}, windows)
        self.assertEqual(windows[0]['frame_akhir_jendela'], 12)
        self.assertFalse(result['rincian'][0]['terdeteksi'])

    def test_window_stops_before_unlabelable(self):
        gt = gt_tim([(1, A), (5, B), (9, B), (13, None), (17, None)])
        windows, _ = bangun_jendela_transisi(gt, 17)
        result = evaluasi_transisi({(13, 0): B}, windows)
        self.assertEqual(windows[0]['frame_akhir_jendela'], 12)
        self.assertEqual(windows[0]['alasan_akhir'], 'UNLABELABLE')
        self.assertEqual(result['transisi_terdeteksi'], 0)
        self.assertIsNone(result['delay_rata2_frame'])

    def test_changed_label_after_unknown_is_excluded(self):
        gt = gt_tim([(1, A), (5, None), (9, B), (13, B), (17, C)])
        windows, excluded = bangun_jendela_transisi(gt, 17)
        self.assertEqual([w['frame_transisi'] for w in windows], [17])
        self.assertEqual(len(excluded), 1)
        self.assertEqual(excluded[0]['frame_label_baru'], 9)

    def test_same_label_reappearing_is_not_transition(self):
        gt = gt_tim([(1, A), (5, None), (9, A), (13, A)])
        windows, excluded = bangun_jendela_transisi(gt, 13)
        self.assertEqual((windows, excluded), ([], []))

    def test_first_identified_label_is_not_transition(self):
        gt = gt_tim([(1, None), (5, B), (9, B)])
        windows, excluded = bangun_jendela_transisi(gt, 9)
        result = evaluasi_transisi({(5, 0): B}, windows)
        self.assertEqual(result['transisi_GT'], 0)
        self.assertIsNone(result['TDR_%'])
        self.assertIsNone(result['delay_rata2_frame'])
        self.assertEqual(excluded, [])

    def test_delay_150_is_included_and_151_is_excluded(self):
        windows, _ = bangun_jendela_transisi(gt_tim([(1, A), (5, B), (200, B)]), 200)
        self.assertEqual(windows[0]['jumlah_frame_diperiksa'], 151)
        for frame, expected in ((155, True), (156, False)):
            with self.subTest(frame=frame):
                result = evaluasi_transisi({(frame, 0): B}, windows)
                self.assertEqual(result['rincian'][0]['terdeteksi'], expected)

    def test_recording_end_and_annotation_end_cap_window(self):
        for last_gt, recording_end, expected_end in ((20, 12, 12), (9, 100, 9)):
            with self.subTest(last_gt=last_gt, recording_end=recording_end):
                gt = gt_tim([(1, A), (5, B), (last_gt, B)])
                windows, _ = bangun_jendela_transisi(gt, recording_end)
                self.assertEqual(windows[0]['frame_akhir_jendela'], expected_end)

    def test_first_match_is_used(self):
        windows, _ = bangun_jendela_transisi(gt_tim([(1, A), (5, B), (20, B)]), 20)
        result = evaluasi_transisi({(6, 0): B, (7, 0): B, (10, 0): B}, windows)
        self.assertEqual(result['rincian'][0]['frame_kecocokan'], 6)
        self.assertEqual(result['delay_rata2_frame'], 1.0)

    def test_teams_are_independent(self):
        gt = {**gt_tim([(1, A), (5, B), (10, B)], 0),
              **gt_tim([(1, B), (5, C), (10, C)], 1)}
        windows, _ = bangun_jendela_transisi(gt, 10)
        result = evaluasi_transisi({(6, 1): B, (7, 1): C}, windows)
        self.assertEqual(result['transisi_GT'], 2)
        self.assertEqual(result['transisi_terdeteksi'], 1)
        self.assertFalse(result['rincian'][0]['terdeteksi'])
        self.assertEqual(result['delay_rata2_frame'], 2.0)

    def test_abstention_and_missing_predictions_are_not_hits(self):
        windows, _ = bangun_jendela_transisi(gt_tim([(1, A), (5, B), (10, B)]), 10)
        result = evaluasi_transisi({(5, 0): None}, windows)
        self.assertEqual(result['transisi_GT'], 1)
        self.assertEqual(result['TDR_%'], 0.0)
        self.assertIsNone(result['delay_rata2_frame'])

    def test_zero_delay_can_be_a_preexisting_label(self):
        windows, _ = bangun_jendela_transisi(gt_tim([(1, A), (5, B), (10, B)]), 10)
        result = evaluasi_transisi({(4, 0): B, (5, 0): B}, windows)
        self.assertEqual(result['delay_rata2_frame'], 0.0)
        self.assertTrue(result['rincian'][0]['target_sudah_tampil_sebelum_awal'])

    def test_zero_window_and_invalid_window(self):
        gt = gt_tim([(1, A), (5, B), (10, B)])
        windows, _ = bangun_jendela_transisi(gt, 10, window=0)
        self.assertEqual(windows[0]['jumlah_frame_diperiksa'], 1)
        self.assertEqual(evaluasi_transisi({(6, 0): B}, windows)['TDR_%'], 0.0)
        with self.assertRaises(ValueError):
            bangun_jendela_transisi(gt, 10, window=-1)


class StabilityMetricsTests(unittest.TestCase):
    def test_unlabelable_gap_is_not_bridged(self):
        gt = gt_tim([(1, A), (5, None), (9, A), (13, A)])
        pred = {(frame, 0): A if frame >= 9 or frame % 2 else B
                for frame in range(1, 14)}
        result = evaluasi_stabilitas(gt, pred)
        self.assertEqual(result['ULCR_jumlah_interval_bingkai'], 4)
        self.assertEqual(result['ULCR_jumlah_perubahan'], 0)

    def test_actual_gt_change_is_not_a_stable_interval(self):
        gt = gt_tim([(1, A), (5, B), (9, B)])
        pred = {(frame, 0): A if frame < 5 else B for frame in range(1, 10)}
        result = evaluasi_stabilitas(gt, pred)
        self.assertEqual(result['ULCR_jumlah_interval_bingkai'], 4)
        self.assertEqual(result['ULCR_per100fr'], 0.0)

    def test_each_interframe_change_is_counted_once(self):
        gt = gt_tim([(1, A), (3, A), (5, A)])
        pred = {(1, 0): A, (2, 0): A, (3, 0): B, (4, 0): B, (5, 0): A}
        result = evaluasi_stabilitas(gt, pred)
        self.assertEqual(result['ULCR_jumlah_interval_bingkai'], 4)
        self.assertEqual(result['ULCR_jumlah_perubahan'], 2)
        self.assertEqual(result['ULCR_per100fr'], 50.0)

    def test_entering_and_leaving_abstention_counts(self):
        gt = gt_tim([(1, A), (3, A)])
        result = evaluasi_stabilitas(gt, {(1, 0): A, (2, 0): None, (3, 0): A})
        self.assertEqual(result['ULCR_jumlah_perubahan'], 2)

    def test_intervals_are_pooled_over_teams(self):
        gt = {**gt_tim([(1, A), (5, A)], 0), **gt_tim([(1, B), (5, B)], 1)}
        pred = {(frame, tm): A if tm == 0 else B for frame in range(1, 6) for tm in (0, 1)}
        pred[(5, 0)] = B
        result = evaluasi_stabilitas(gt, pred)
        self.assertEqual(result['ULCR_jumlah_interval_bingkai'], 8)
        self.assertEqual(result['ULCR_per100fr'], 12.5)

    def test_no_eligible_interval_is_undefined(self):
        result = evaluasi_stabilitas(gt_tim([(1, A), (5, B)]), {})
        self.assertIsNone(result['ULCR_per100fr'])


if __name__ == '__main__':
    unittest.main()
