"""Primary-clip evaluation from raw per-frame candidates (Table 1)."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from ar_taktik import DEFAULT_SECONDS, VALID_FORMATIONS, TemporalMemory, timeout_frames
from transition_metrics import bangun_jendela_transisi, evaluasi_stabilitas, evaluasi_transisi

# Fixed inclusive TDR search horizon, independent of memory duration.
WINDOW_TRANSISI = 150
PRIMARY_FPS = 30


def baca_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        contoh = f.readline()
        f.seek(0)
        delim = ';' if contoh.count(';') > contoh.count(',') else ','
        return list(csv.DictReader(f, delimiter=delim))


def parse_form(s):
    s = (s or '').strip()
    if s in ('', '---', 'Menghitung...', 'UNLABELABLE', 'unknown'):
        return None
    return tuple(int(x) for x in s.split('-'))


def dekat(a, b):
    """Exact atau redistribusi satu pemain antar dua lini; kedua total wajib 10.

    Lini tidak harus bersebelahan. Abstain, triple tidak lengkap, dan jumlah
    pemain yang kurang/lebih dari sepuluh tidak memenuhi toleransi.
    """
    if a is None or b is None or len(a) != 3 or len(b) != 3:
        return False
    if any(n < 0 for n in (*a, *b)) or sum(a) != 10 or sum(b) != 10:
        return False
    return sum(abs(x - y) for x, y in zip(a, b)) in (0, 2)



def load_primary(log, annotations):
    """Read candidates only. Recorded output labels may use a different timeout."""
    candidates, gt, levels = {}, {}, {}
    for r in baca_csv(log):
        key = int(r['frame']), int(r['team_id'])
        count, form = int(r['n_outfield']), parse_form(r['kandidat'])
        if key in candidates or count < 0 or (form is not None and
                (len(form) != 3 or min(form) < 0 or sum(form) != count)):
            raise ValueError(f"Invalid or duplicate candidate at {key}")
        candidates[key] = count, form
    if not candidates or set(candidates) != {(i, t) for i in range(1, max(candidates)[0]+1) for t in (0, 1)}:
        raise ValueError("Expected one record for each team in every frame, starting at 1")
    for r in baca_csv(annotations):
        key = int(r['frame']), int(r['team_id'])
        if key not in candidates or key in gt:
            raise ValueError(f"Unmatched or duplicate annotation at {key}")
        levels[key] = r["kategori"].strip()
        gt[key] = parse_form(r["gt_formation"])
        if (levels[key] not in ("L1", "L2", "L3") or
                (levels[key] == "L3") != (gt[key] is None) or
                (gt[key] is not None and not dekat(gt[key], gt[key]))):
            raise ValueError(f"Invalid reference at {key}")
    if not any(gt.values()):
        raise ValueError("No evaluable annotations")
    return dict(sorted(candidates.items())), gt, levels


def replay_candidates(candidates, fps, seconds):
    """Replay full frames in order. Zero selects validation without retention."""
    labels, states = {}, {}
    memories = {t: TemporalMemory(timeout_frames(fps, seconds)) for t in (0, 1)} if seconds else {}
    for key in sorted(candidates):
        count, form = candidates[key]
        if seconds == 0:
            labels[key] = form if count == 10 and form in VALID_FORMATIONS else None
            states[key] = "valid" if labels[key] else "abstain"
        else:
            memory = memories[key[1]]
            states[key] = memory.update(form, count)
            labels[key] = memory.label
    return labels, states


def primary_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--log", type=Path, default=Path("log_formasi_per_frame.csv"))
    parser.add_argument("--gt", type=Path, default=Path("gt_template.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/primary_metrics"))
    return parser.parse_args()


def tulis_rincian(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: '-'.join(map(str, v)) if isinstance(v, tuple) else v
                             for k, v in row.items()})


def report(candidates, gt, destination):
    """Compute all three configurations over exactly the same candidate sequence."""
    destination.mkdir(parents=True, exist_ok=True)
    V = sorted(k for k in gt if gt[k] is not None)
    jendela_transisi, transisi_dikecualikan = bangun_jendela_transisi(
        gt, max(candidates)[0], WINDOW_TRANSISI)
    rincian_transisi = []
    rincian_stabilitas = []

    def evaluasi(pred, nama):
        benar = sum(1 for k in V if pred.get(k) == gt[k])
        near  = sum(1 for k in V if pred.get(k) is not None and dekat(pred[k], gt[k]))
        cover = sum(1 for k in V if pred.get(k) is not None)
        fa_cov = (benar / cover) if cover else None

        # --- ULCR: GT sama pada sampel berurutan, tanpa melewati UNLABELABLE ---
        stabilitas = evaluasi_stabilitas(gt, pred)
        rincian_stabilitas.extend({'konfigurasi': nama, **r} for r in stabilitas['rincian'])

        # --- SLF: label tampil salah tapi merupakan GT masa lalu tim tsb ---
        masa_lalu = defaultdict(set)
        slf = 0
        for k in V:
            p = pred.get(k)
            if p is not None and p != gt[k] and p in masa_lalu[k[1]]:
                slf += 1
            masa_lalu[k[1]].add(gt[k])
        slf = slf / len(V) * 100

        # --- Transisi teramati + kecocokan pertama dalam jendela fase ---
        transisi = evaluasi_transisi(pred, jendela_transisi)
        rincian_transisi.extend({'konfigurasi': nama, **r} for r in transisi['rincian'])

        return {
            'konfigurasi': nama,
            'instance_valid': len(V),
            'FA_exact_%': round(benar / len(V) * 100, 1),
            'FA_near_%': round(near / len(V) * 100, 1),
            'Coverage_%': round(cover / len(V) * 100, 1),
            'FA_cov_%': round(fa_cov * 100, 1) if cover else None,
            'ULCR_per100fr': stabilitas['ULCR_per100fr'],
            'ULCR_jumlah_perubahan': stabilitas['ULCR_jumlah_perubahan'],
            'ULCR_jumlah_interval_bingkai': stabilitas['ULCR_jumlah_interval_bingkai'],
            'SLF_%': round(slf, 1),
            'transisi_GT': transisi['transisi_GT'],
            'transisi_terdeteksi': transisi['transisi_terdeteksi'],
            'transisi_lintas_UNLABELABLE_dikecualikan': len(transisi_dikecualikan),
            'TDR_%': transisi['TDR_%'],
            'delay_rata2_frame': transisi['delay_rata2_frame'],
        }


    raw = {k: form for k, (_, form) in candidates.items()}
    validation, _ = replay_candidates(candidates, PRIMARY_FPS, 0)
    memory, status = replay_candidates(candidates, PRIMARY_FPS, DEFAULT_SECONDS)
    hasil = [
        evaluasi(raw, "Instantaneous decoding"),
        evaluasi(validation, "Validation only"),
        evaluasi(memory, f"Validation + memory ({DEFAULT_SECONDS} s)"),
    ]
    tulis_rincian(destination / "hasil_evaluasi.csv", hasil, list(hasil[0]))
    dist = Counter(status[k] for k in V)
    tulis_rincian(destination / "rincian_tdr.csv", rincian_transisi, [
        'konfigurasi', 'team_id', 'frame_sebelum', 'frame_transisi', 'gt_sebelum',
        'gt_baru', 'frame_batas_gt_berikutnya', 'frame_akhir_jendela', 'maks_delay_frame',
        'jumlah_frame_diperiksa', 'alasan_akhir', 'target_sudah_tampil_sebelum_awal',
        'terdeteksi', 'frame_kecocokan', 'delay_frame',
    ])
    tulis_rincian(destination / "transisi_tdr_dikecualikan.csv", transisi_dikecualikan, [
        'team_id', 'frame_sebelum', 'frame_label_baru', 'gt_sebelum', 'gt_baru',
        'frame_awal_unlabelable', 'frame_akhir_sampel_unlabelable', 'alasan',
    ])
    tulis_rincian(destination / "rincian_ulcr.csv", rincian_stabilitas, [
        'konfigurasi', 'team_id', 'frame_awal', 'frame_akhir', 'gt',
        'jumlah_interval_bingkai', 'jumlah_perubahan',
    ])


    return hasil, dist


if __name__ == "__main__":
    args = primary_args(__doc__)
    candidates, gt, _ = load_primary(args.log, args.gt)
    results, distribution = report(candidates, gt, args.out_dir)
    for row in results:
        print(row)
    print("Memory statuses:", dict(distribution))
    print("Output directory:", args.out_dir)
