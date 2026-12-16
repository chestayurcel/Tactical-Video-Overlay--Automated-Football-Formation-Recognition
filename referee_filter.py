from collections import deque

import cv2
import numpy as np
from sklearn.cluster import KMeans


def pisahkan_pemain_dan_wasit(warna, posisi_kaki, prediksi_wasit):
    """Kembalikan mask pemain dan indeks satu wasit tengah, bila bisa dipastikan."""
    prediksi_wasit = np.asarray(prediksi_wasit, dtype=bool)
    pemain = ~prediksi_wasit
    if len(warna) < 4 or not prediksi_wasit.any():
        return pemain, None

    warna = np.asarray(warna, dtype=np.float32)
    jumlah_klaster = min(3, len(np.unique(warna, axis=0)))
    if jumlah_klaster < 2:
        return pemain, None

    model = KMeans(n_clusters=jumlah_klaster, n_init=3, random_state=42)
    grup = model.fit_predict(warna)
    jumlah = np.bincount(grup, minlength=jumlah_klaster)
    urutan = np.argsort(-jumlah, kind="stable")
    if jumlah[urutan[1]] < 2:
        return pemain, None
    if jumlah_klaster == 3 and jumlah[urutan[1]] == jumlah[urutan[2]]:
        return pemain, None

    tim = urutan[:2]
    pusat = model.cluster_centers_[tim]
    beda_tim = np.linalg.norm(pusat[0] - pusat[1])
    if beda_tim < 0.04:
        return pemain, None

    jarak = np.linalg.norm(warna[:, None] - pusat, axis=2)
    radius = np.array([
        max(0.04, beda_tim * 0.30, np.percentile(jarak[grup == cluster, i], 80) * 2.5)
        for i, cluster in enumerate(tim)
    ])
    warna_tim = (jarak <= radius).any(axis=1)
    tim_terdekat = np.argmin(jarak, axis=1)
    calon_sewarna = np.bincount(
        tim_terdekat[prediksi_wasit & warna_tim], minlength=2
    )
    jarak_jersey = np.linalg.norm(warna[:, None] - warna, axis=2)
    rekan_dekat = (jarak_jersey[:, ~prediksi_wasit] <= 0.018).sum(axis=1)
    # Terima kembali kandidat yang sangat mirip dengan beberapa pemain, atau
    # bagian dari satu kelompok jersey dengan lebih dari tiga dugaan wasit.
    pemain |= warna_tim & ((rekan_dekat >= 2) | (calon_sewarna[tim_terdekat] > 3))

    # Posisi pemain menjadi perkiraan area permainan aktif dalam gambar.
    # Wasit garis di luar area ini tidak menjadi kandidat wasit tengah.
    kaki = np.asarray(posisi_kaki, dtype=np.float32)
    if warna_tim.sum() < 3:
        return pemain, None
    area = cv2.convexHull(kaki[warna_tim])
    if cv2.contourArea(area) == 0:
        return pemain, None
    di_area = np.array([
        cv2.pointPolygonTest(area, tuple(map(float, posisi)), False) >= 0
        for posisi in kaki
    ])
    kandidat = np.flatnonzero(prediksi_wasit & ~warna_tim & di_area)
    if len(kandidat) != 1:
        return pemain, None

    wasit = int(kandidat[0])
    baju_wasit = jarak_jersey[wasit] <= 0.04
    if np.count_nonzero(di_area & baju_wasit) != 1:
        return pemain, None

    pemain[wasit] = False
    # Abaikan petugas di luar area aktif yang memakai warna seragam wasit.
    pemain[~warna_tim & ~di_area & baju_wasit] = False
    return pemain, wasit


def kandidat_wasit_visual(warna, kecerahan, kaki, kotak, pemain, track_ids):
    """Cari satu kandidat berjersey gelap yang berbeda dari kelompok pemain."""
    if len(warna) < 8:
        return None

    tinggi = kotak[:, 3] - kotak[:, 1]
    jarak_kaki = np.linalg.norm(kaki[:, None] - kaki, axis=2)
    subjek_berbeda = jarak_kaki >= 0.25 * np.minimum(tinggi[:, None], tinggi)
    beda_warna = np.linalg.norm(warna[:, None] - warna, axis=2)
    beda_cahaya = np.abs(kecerahan[:, None] - kecerahan)
    beda_jersey = np.hypot(beda_warna / 0.075, beda_cahaya / 0.19)
    beda_jersey[~subjek_berbeda] = np.inf
    jarak_ke_rekan_kedua = np.partition(beda_jersey, 1, axis=1)[:, 1]

    # Kaus hitam dapat tampak hampir sama dengan kaus putih setelah normalisasi RGB.
    # Untuk kandidat tanpa dukungan kelas YOLO, minta kontras luminans yang kuat.
    batas_gelap = np.quantile(kecerahan, 0.20) - 0.10
    kandidat = np.flatnonzero(
        (kecerahan <= batas_gelap)
        & (np.ptp(warna, axis=1) <= 0.18)
        & (jarak_ke_rekan_kedua >= 1.15)
    )
    pasangan_sewarna = np.triu((beda_warna <= 0.065) & subjek_berbeda, 1)
    masuk_akal = []
    for i in kandidat:
        if track_ids[i] is None:
            continue
        rekan = pemain & subjek_berbeda[i]
        if np.count_nonzero(rekan) < 6:
            continue
        pasangan_rekan = pasangan_sewarna & rekan[:, None] & rekan
        variasi_cahaya = beda_cahaya[pasangan_rekan]
        # Bayangan di satu bagian lapangan dapat membuat jersey yang sama tampak gelap.
        if len(variasi_cahaya) < 5 or np.quantile(variasi_cahaya, 0.90) > 0.24:
            continue
        hull = cv2.convexHull(kaki[rekan])
        if cv2.contourArea(hull) == 0:
            continue
        jarak_area = cv2.pointPolygonTest(hull, tuple(map(float, kaki[i])), True)
        if jarak_area >= -0.30 * tinggi[i]:
            masuk_akal.append(i)

    masuk_akal.sort(key=lambda i: jarak_ke_rekan_kedua[i], reverse=True)
    if not masuk_akal:
        return None
    if len(masuk_akal) > 1 and jarak_ke_rekan_kedua[masuk_akal[0]] - jarak_ke_rekan_kedua[masuk_akal[1]] < 0.30:
        return None
    return int(masuk_akal[0])


class TemporalRefereeFilter:
    """Konfirmasi peran satu wasit tengah pada track yang konsisten."""

    def __init__(self):
        self.suara = deque(maxlen=8)
        self.track_wasit = None
        self.warna_wasit = None
        self.kecerahan_wasit = None
        self.bingkai_tanpa_bukti = 0

    def update(self, warna, posisi_kaki, prediksi_wasit, kecerahan, track_ids, kotak):
        pemain, wasit_terdeteksi = pisahkan_pemain_dan_wasit(warna, posisi_kaki, prediksi_wasit)
        warna = np.asarray(warna, dtype=np.float32)
        kecerahan = np.asarray(kecerahan, dtype=np.float32)
        kaki = np.asarray(posisi_kaki, dtype=np.float32)
        kotak = np.asarray(kotak, dtype=np.float32)

        kandidat = kandidat_wasit_visual(warna, kecerahan, kaki, kotak, pemain, track_ids)
        if kandidat is not None and wasit_terdeteksi is not None:
            if track_ids[kandidat] != track_ids[wasit_terdeteksi]:
                kandidat = None
        track_kandidat = track_ids[kandidat] if kandidat is not None else None
        self.suara.append(track_kandidat)
        self.bingkai_tanpa_bukti += 1

        if track_kandidat is not None and (track_kandidat == self.track_wasit or self.suara.count(track_kandidat) >= 5):
            self.track_wasit = track_kandidat
            self.warna_wasit = warna[kandidat]
            self.kecerahan_wasit = kecerahan[kandidat]
            self.bingkai_tanpa_bukti = 0
        elif self.bingkai_tanpa_bukti >= 12:
            self.track_wasit = None

        if self.track_wasit is None or self.track_wasit not in track_ids:
            return pemain, wasit_terdeteksi
        wasit = track_ids.index(self.track_wasit)
        if (np.linalg.norm(warna[wasit] - self.warna_wasit) > 0.075
                or abs(kecerahan[wasit] - self.kecerahan_wasit) > 0.14):
            return pemain, wasit_terdeteksi

        # Jika detektor memberi dua kelas pada subjek yang sama, buang kotak
        # kedua hanya saat posisinya hampir identik dengan wasit terkonfirmasi.
        luas = np.prod(kotak[:, 2:] - kotak[:, :2], axis=1)
        irisan = np.maximum(
            np.minimum(kotak[:, 2:], kotak[wasit, 2:]) - np.maximum(kotak[:, :2], kotak[wasit, :2]), 0
        ).prod(axis=1)
        gabungan = luas + luas[wasit] - irisan
        pemain[irisan >= 0.85 * gabungan] = False
        return pemain, wasit
