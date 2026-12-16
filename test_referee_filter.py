import unittest

from referee_filter import TemporalRefereeFilter, pisahkan_pemain_dan_wasit


class RefereeFilterTests(unittest.TestCase):
    kuning = (0.48, 0.46, 0.06)
    putih_hijau = (0.27, 0.43, 0.30)
    wasit = (0.34, 0.25, 0.41)
    kaki_tim = [(20, 20), (20, 80), (40, 30), (40, 70),
                (80, 20), (80, 80), (60, 30), (60, 70)]

    def pisahkan(self, warna_tambahan, kaki_tambahan, prediksi):
        warna = [self.kuning] * 4 + [self.putih_hijau] * 4 + warna_tambahan
        return pisahkan_pemain_dan_wasit(warna, self.kaki_tim + kaki_tambahan, prediksi)

    def test_memulihkan_tim_kuning_yang_diprediksi_sebagai_wasit(self):
        pemain, wasit = self.pisahkan([self.wasit], [(50, 50)], [True]*4 + [False]*4 + [True])
        self.assertEqual(wasit, 8)
        self.assertEqual(pemain.tolist(), [True]*8 + [False])

    def test_memulihkan_pemain_saat_wasit_tidak_terlihat(self):
        pemain, wasit = self.pisahkan([], [], [True]*4 + [False]*4)
        self.assertIsNone(wasit)
        self.assertTrue(pemain.all())

    def test_memulihkan_satu_pemain_dengan_dua_rekan_berjersey_sama(self):
        pemain, wasit = self.pisahkan(
            [self.wasit], [(50, 50)], [True] + [False]*7 + [True]
        )
        self.assertEqual(wasit, 8)
        self.assertEqual(pemain.tolist(), [True]*8 + [False])

    def test_satu_wasit_tengah_dengan_dua_wasit_garis(self):
        pemain, wasit = self.pisahkan(
            [self.wasit]*3, [(50, 50), (45, 10), (55, 90)], [False]*8 + [True, False, False]
        )
        self.assertEqual(wasit, 8)
        self.assertEqual(pemain.tolist(), [True]*8 + [False]*3)

    def test_dua_kandidat_tengah_tidak_dipaksa_menjadi_satu(self):
        pemain, wasit = self.pisahkan(
            [self.wasit]*2, [(50, 50), (45, 55)], [False]*8 + [True]*2
        )
        self.assertIsNone(wasit)
        self.assertEqual(pemain.tolist(), [True]*8 + [False]*2)

    def test_kandidat_tengah_berbagi_warna_dengan_orang_lain_di_area(self):
        pemain, wasit = self.pisahkan(
            [self.wasit]*2, [(50, 50), (45, 55)], [False]*8 + [True, False]
        )
        self.assertIsNone(wasit)
        self.assertEqual(pemain.tolist(), [True]*8 + [False, True])

    def test_wasit_garis_saja_tidak_disebut_wasit_tengah(self):
        pemain, wasit = self.pisahkan([self.wasit], [(45, 10)], [False]*8 + [True])
        self.assertIsNone(wasit)
        self.assertEqual(pemain.tolist(), [True]*8 + [False])

    def test_warna_pemain_yang_berbeda_tidak_cukup_untuk_menebak_wasit(self):
        pemain, wasit = self.pisahkan([self.wasit], [(50, 50)], [False]*9)
        self.assertIsNone(wasit)
        self.assertTrue(pemain.all())

    def test_warna_tidak_terpisah_mempertahankan_status_pemain(self):
        pemain, wasit = pisahkan_pemain_dan_wasit(
            [self.kuning]*5, self.kaki_tim[:5], [False, False, False, True, False]
        )
        self.assertIsNone(wasit)
        self.assertEqual(pemain.tolist(), [True, True, True, False, True])


class TemporalRefereeFilterTests(unittest.TestCase):
    warna = [(0.48, 0.26, 0.26)] * 4 + [(0.33, 0.34, 0.33)] * 4 + [(0.35, 0.38, 0.27)]
    cahaya = [0.56] * 4 + [0.80] * 4 + [0.19]
    kaki = RefereeFilterTests.kaki_tim + [(50, 50)]

    def update(self, filter_wasit, cahaya=None, kotak_ganda=False):
        kotak = [(x - 4, y - 18, x + 4, y) for x, y in self.kaki]
        warna, kaki = list(self.warna), list(self.kaki)
        kecerahan = list(cahaya if cahaya is not None else self.cahaya)
        prediksi = [False] * len(warna)
        if kotak_ganda:
            warna += [warna[-1], warna[0]]
            kaki += [kaki[-1], (56, 50)]
            kecerahan += [kecerahan[-1], kecerahan[0]]
            kotak += [kotak[-1], (52, 32, 60, 50)]
            prediksi += [True, False]
        return filter_wasit.update(warna, kaki, prediksi, kecerahan, list(range(len(warna))), kotak)

    def test_wasit_berlabel_player_memerlukan_bukti_antarbingkai(self):
        filter_wasit = TemporalRefereeFilter()
        for _ in range(4):
            mask, wasit = self.update(filter_wasit)
            self.assertIsNone(wasit)
            self.assertTrue(mask.all())
        mask, wasit = self.update(filter_wasit)
        self.assertEqual(wasit, 8)
        self.assertEqual(mask.tolist(), [True] * 8 + [False])

        mask, wasit = self.update(filter_wasit, kotak_ganda=True)
        self.assertEqual(wasit, 8)
        self.assertEqual(mask.tolist(), [True] * 8 + [False, False, True])

        for _ in range(12):
            filter_wasit.update([], [], [], [], [], [])
        mask, wasit = self.update(filter_wasit)
        self.assertIsNone(wasit)
        self.assertTrue(mask.all())

    def test_bayangan_pada_jersey_sewarna_menahan_inferensi_wasit(self):
        filter_wasit = TemporalRefereeFilter()
        cahaya = [0.33, 0.70, 0.71, 0.72, 0.40, 0.80, 0.81, 0.82, 0.19]
        for _ in range(8):
            mask, wasit = self.update(filter_wasit, cahaya=cahaya)
            self.assertIsNone(wasit)
            self.assertTrue(mask.all())


if __name__ == "__main__":
    unittest.main()
