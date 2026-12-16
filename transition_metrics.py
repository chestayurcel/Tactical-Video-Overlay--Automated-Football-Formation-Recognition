"""Metrik temporal atas sampel GT, tanpa melompati UNLABELABLE.

GT tidak diinterpolasi melintasi UNLABELABLE. Di antara sampel teridentifikasi,
label diasumsikan tetap sampai sampel perubahan berikutnya. Awal transisi adalah
sampel pertama dengan label baru, bukan waktu perubahan taktis yang diketahui
secara eksak. Satu kecocokan sudah cukup; tidak disyaratkan pergantian label
prediksi atau persistensi. Delay nol dapat berasal dari label yang sudah tampil.
"""

from collections import defaultdict


def evaluasi_stabilitas(gt, pred):
    """ULCR pada pasangan sampel GT berurutan, teridentifikasi, dan sama.

    Tidak melompati UNLABELABLE. Label GT diasumsikan tetap di antara dua
    sampel yang memenuhi syarat. Pembilang menghitung perubahan label output,
    termasuk masuk/keluar abstain; penyebut menjumlahkan selisih indeks bingkai
    per tim. Ini tidak mengukur jitter posisi pemain atau akurasi taktis.
    """
    per_tim = defaultdict(list)
    for (frame, team_id), label in gt.items():
        per_tim[team_id].append((frame, label))

    rincian = []
    for team_id, sampel in sorted(per_tim.items()):
        sampel.sort()
        for (awal, g_awal), (akhir, g_akhir) in zip(sampel, sampel[1:]):
            if g_awal is None or g_akhir is None or g_awal != g_akhir:
                continue
            perubahan = sum(pred.get((frame, team_id)) != pred.get((frame - 1, team_id))
                            for frame in range(awal + 1, akhir + 1))
            rincian.append({
                'team_id': team_id,
                'frame_awal': awal,
                'frame_akhir': akhir,
                'gt': g_awal,
                'jumlah_interval_bingkai': akhir - awal,
                'jumlah_perubahan': perubahan,
            })

    total_interval = sum(r['jumlah_interval_bingkai'] for r in rincian)
    total_perubahan = sum(r['jumlah_perubahan'] for r in rincian)
    return {
        'ULCR_per100fr': round(total_perubahan / total_interval * 100, 2)
        if total_interval else None,
        'ULCR_jumlah_perubahan': total_perubahan,
        'ULCR_jumlah_interval_bingkai': total_interval,
        'rincian': rincian,
    }


def bangun_jendela_transisi(gt, akhir_frame, window=150):
    """Bangun jendela bersama untuk semua konfigurasi dan daftar pengecualian.

    gt: {(frame, team_id): triple atau None}; None mencakup UNLABELABLE.
    window adalah delay maksimum inklusif: 0 sampai 150 berarti hingga 151
    posisi bingkai. Jendela juga berhenti sebelum perubahan/UNLABELABLE pertama
    berikutnya, atau pada akhir rentang anotasi/rekaman (mana yang lebih awal).
    """
    if not isinstance(window, int) or window < 0:
        raise ValueError('window harus bilangan bulat nonnegatif')

    per_tim = defaultdict(list)
    for (frame, team_id), label in gt.items():
        per_tim[team_id].append((frame, label))

    jendela, dikecualikan = [], []
    for team_id, sampel in sorted(per_tim.items()):
        sampel.sort()
        akhir_data = min(akhir_frame, sampel[-1][0])
        fase = []
        for frame, label in sampel:
            if not fase or fase[-1]['label'] != label:
                fase.append({'awal': frame, 'akhir_sampel': frame, 'label': label})
            else:
                fase[-1]['akhir_sampel'] = frame

        valid_terakhir = None
        for i, sekarang in enumerate(fase):
            awal, target = sekarang['awal'], sekarang['label']
            if awal > akhir_data:
                break
            if target is None:
                continue
            sebelum = fase[i - 1] if i else None
            if sebelum is None:
                valid_terakhir = sekarang
                continue
            if sebelum['label'] is None:
                # Catat hanya perubahan lintas gap yang masuk hitungan lama.
                if valid_terakhir is not None and valid_terakhir['label'] != target:
                    dikecualikan.append({
                        'team_id': team_id,
                        'frame_sebelum': valid_terakhir['akhir_sampel'],
                        'frame_label_baru': awal,
                        'gt_sebelum': valid_terakhir['label'],
                        'gt_baru': target,
                        'frame_awal_unlabelable': sebelum['awal'],
                        'frame_akhir_sampel_unlabelable': sebelum['akhir_sampel'],
                        'alasan': 'Perubahan lintas UNLABELABLE; waktu peralihan tidak diketahui',
                    })
                valid_terakhir = sekarang
                continue

            berikut = fase[i + 1] if i + 1 < len(fase) else None
            batas = {'BATAS_DELAY': awal + window, 'AKHIR_DATA': akhir_data}
            if berikut is not None:
                jenis = 'UNLABELABLE' if berikut['label'] is None else 'TRANSISI_GT'
                batas[jenis] = berikut['awal'] - 1
            akhir = min(batas.values())
            jendela.append({
                'team_id': team_id,
                'frame_sebelum': sebelum['akhir_sampel'],
                'frame_transisi': awal,
                'gt_sebelum': sebelum['label'],
                'gt_baru': target,
                'frame_batas_gt_berikutnya': berikut['awal'] if berikut else None,
                'frame_akhir_jendela': akhir,
                'maks_delay_frame': akhir - awal,
                'jumlah_frame_diperiksa': akhir - awal + 1,
                'alasan_akhir': '|'.join(k for k, v in batas.items() if v == akhir),
            })
            valid_terakhir = sekarang

    return jendela, dikecualikan


def evaluasi_transisi(pred, jendela):
    """Nilai kecocokan pertama dalam setiap jendela; prediksi hilang bukan hit."""
    rincian, delays = [], []
    for event in jendela:
        team_id = event['team_id']
        awal, akhir = event['frame_transisi'], event['frame_akhir_jendela']
        target = event['gt_baru']
        cocok = next((frame for frame in range(awal, akhir + 1)
                      if pred.get((frame, team_id)) == target), None)
        delay = cocok - awal if cocok is not None else None
        if delay is not None:
            delays.append(delay)
        rincian.append({
            **event,
            'target_sudah_tampil_sebelum_awal': pred.get((awal - 1, team_id)) == target,
            'terdeteksi': cocok is not None,
            'frame_kecocokan': cocok,
            'delay_frame': delay,
        })

    return {
        'transisi_GT': len(jendela),
        'transisi_terdeteksi': len(delays),
        'TDR_%': round(len(delays) / len(jendela) * 100, 1) if jendela else None,
        'delay_rata2_frame': round(sum(delays) / len(delays), 1) if delays else None,
        'rincian': rincian,
    }
