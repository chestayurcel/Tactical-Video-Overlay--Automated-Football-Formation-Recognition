# Tactical Video Overlay

**Evaluating Temporal Memory for Stabilizing Football Formation Labels in Broadcast Video**

Chesta Yurcel Zebada and Nasy'an Taufiq Al Ghifari, Universitas Muhammadiyah Yogyakarta

This repository supports the journal manuscript. The reproducibility snapshot is tagged `sivp-replay-v1`. The code separates candidate generation from the choice of what to display when a candidate fails validation.

## Reproduce the paper from Online Resource 1

Use Python 3.10 or later. The replay uses the standard library and runs without a GPU, video files or detector weights. The authors supply `ESM_1.zip` separately as Online Resource 1. Point the command at your copy of that archive. The repository contains the primary annotations and aggregate results. Full frame logs and SNGS-009 annotations are in the supplement.

```bash
git clone https://github.com/chestayurcel/Tactical-Video-Overlay--Automated-Football-Formation-Recognition.git
cd Tactical-Video-Overlay--Automated-Football-Formation-Recognition
git switch --detach sivp-replay-v1
python replay_esm.py /path/to/ESM_1.zip --out-dir runs/replay
```

[replay_esm.py](replay_esm.py) reads candidates and player counts in frame order, starts each team with empty memory and evaluates outputs against the manual annotations. It checks validation, every invalid-run counter, the 4 s and 5 s labels and states, all 24 sensitivity rows and all 26 display-change rows. A mismatch raises an error. Omit `--out-dir` for a read-only check.

The SHA-256 digest of the `ESM_1.zip` file tested with this release is `e892adda8786e08f09036e4a8f2e9629ea9dccd835d3e846c7808a26d9fbcfda`. Repacking a ZIP can change this digest even if the CSVs are identical.

| Manuscript | Where to check |
|---|---|
| Table 1 | [Primary comparison](hasil_evaluasi.csv) and the regenerated `hasil_evaluasi.csv`. The diagnostics in the output directory include per-interval changes and transition windows. |
| Tables 2 and 3 | Console output for the mutually exclusive error categories and retention durations. |
| Tables 4 and 5 | [Timeout results](results/timeout_results.csv) for both annotation subsets and all durations. Zero denotes validation alone. |
| Display continuity | [Changes in the display](results/display_changes.csv) split into appearances, disappearances and direct switches. The mode column identifies each baseline. |

## Results and interpretation

Each row uses all evaluable L1 and L2 frame–team pairs for that clip. ULCR counts changes per 100 eligible frame-to-frame steps. Percentages below are rounded from counts.

| Clip | Configuration | Coverage | Exact | Within one player | Stale | ULCR |
|---|---|---:|---:|---:|---:|---:|
| Primary (1,258) | Instantaneous | 100.0% | 14.2% | 42.8% | 24.0% | 16.26 |
| Primary | Validation only | 49.8% | 14.2% | 39.4% | 24.0% | 8.62 |
| Primary | Validation + 4 s | 97.5% | 26.9% | 75.0% | 44.8% | 2.04 |
| SNGS-009 (87) | Validation only | 2.3% | 0.0% | 2.3% | 0.0% | 2.85 |
| SNGS-009 | Validation + 4 s | 50.6% | 6.9% | 29.9% | 0.0% | 1.63 |

On the primary clip, memory reduced changes to or from a blank display from 345 to 4. Direct switches rose from 35 to 86 as more labels became visible. On the 1,966 steps where both methods showed labels in both frames, they made the same 35 switches. SNGS-009 had only one such common step. Its six exact matches came from one L2 episode.

The original runs logged a five-second timeout. The journal experiment replayed 1–5 s on each fixed stream. Three, four and five seconds gave identical exact matches. Four seconds reduced interruptions relative to three. The fifth second added eight stale outputs on the primary clip and seven on SNGS-009. We selected four seconds for continuity using these same clips. This choice is exploratory.

### Rules used in the evaluation

- **Instantaneous decoding** returns the available candidate. **Validation** requires ten outfield players and a candidate in the eleven-entry dictionary in [ar_taktik.py](ar_taktik.py).
- Every valid candidate resets the counter, including a repeated formation. The previous label is retained only while the run of invalid frames is shorter than the timeout. At 30 fps the four-second limit is 120 frames. At 25 fps it is 100.
- **Tolerance** includes exact matches. Both triples must contain ten players and their L1 distance must be 0 or 2. The primary result is 944/1,258. The 209 one-player shifts in Table 2 exclude higher-priority error categories.
- **Stale** means the current output is incorrect and matches an earlier eligible annotation of that team. Of the 563 stale cases at four seconds, 261 were retained and 302 came from current candidates. Table 2 assigns 23 of the 563 to reversed order before counting the remaining 540 as stale.
- **L1** denotes full visibility and **L2** a formation inferred from partial visibility. L3 is excluded. For L1 alone, L2 and L3 both break eligible intervals. The history for stale labels uses earlier annotations in the selected subset and persists across gaps. An empty conditional percentage indicates zero displayed labels.
- [Temporal metrics](transition_metrics.py) count changes only between adjacent eligible samples with equal ground truth, using every intervening frame. The primary **transition detection** window ends at the earliest of 150 frames after the change, the frame before a new label or excluded sample, and the end of the annotated video. This window stays fixed across timeouts. Four changes across unlabelable gaps are excluded, leaving 50 transitions.

## Run the video pipeline separately

Install the vision dependencies with `python -m pip install -r requirements.txt` in a virtual environment. Supply a compatible fine-tuned YOLOv8m checkpoint and footage you are authorized to use. The repository does not distribute either broadcast clip or the checkpoint. The archived evaluation used the original fine-tuned detector, with YOLO image size 640, confidence 0.15 and class-wise NMS IoU 0.60. The recorded SNGS-009 environment included Ultralytics 8.4.60 and PyTorch 2.5.1+cu121.

| Profile | Input used in the paper | Candidate generation |
|---|---|---|
| `primary` (default) | 3,670 frames at 30 fps | ByteTrack receives the NMS output directly. Only the player class enters team assignment. |
| `sngs-009` | 621 frames at 25 fps, source frames 20–640 inclusive from the [SoccerNet-GSR 2025 challenge split](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) | [Player deduplication](player_dedup.py) before tracking and [referee filtering](referee_filter.py) after tracking, before team assignment. |

The SNGS-009 command expects the already trimmed segment. Local frame 1 maps to source frame 20. Both pipelines use jersey clustering, voting, and spatial k-means on image coordinates to group outfield players into three lines. The two additional filters and viewing conditions differ between clips. Compare the memory settings within each clip. Some primary scenes overlap with detector fine-tuning data.

```bash
python ar_taktik.py --profile primary --video video_utama.mp4 --weights best.pt --output-dir runs/primary
python ar_taktik.py --profile sngs-009 --video SNGS-009.mp4 --weights best.pt --output-dir runs/sngs009
python evaluate_formation.py --log runs/primary/log_formasi_per_frame.csv --gt gt_template.csv
python investigasi_fa.py --log runs/primary/log_formasi_per_frame.csv --gt gt_template.csv
```

Use a fresh output directory. Add `--log-only` to skip AVI encoding, `--limit 30` for a short test, or `--timeout-seconds 5` for the historical setting. The two primary analysis commands always replay four-second memory from raw candidates, even when the input log contains an older output column. They write to `runs/primary_metrics` by default. [gt_template.csv](gt_template.csv) is specific to the original primary clip and its team IDs. Check team mapping when generating a new stream.

The primary candidate code is preserved at [3758a60](https://github.com/chestayurcel/Tactical-Video-Overlay--Automated-Football-Formation-Recognition/tree/3758a603830b547bf8aead91cbf64562d628a285). The SNGS-009 filter implementation is preserved at [9c029ed](https://github.com/chestayurcel/Tactical-Video-Overlay--Automated-Football-Formation-Recognition/tree/9c029ed4645e3f10b53be05bac291476ecd6487d). The original SNGS-009 runner used the trimmed video and set the five-second memory timeout to 125 frames. The current entry point derives the timeout from the actual frame rate.

## Tests

```bash
# Standard library only
python -m unittest test_journal_replay test_transition_metrics
# With vision dependencies
python -m unittest test_player_dedup test_referee_filter
```

## Attribution

To cite the code, use Chesta Yurcel Zebada and Nasy'an Taufiq Al Ghifari (2026), *Tactical Video Overlay*, version [`sivp-replay-v1`](https://github.com/chestayurcel/Tactical-Video-Overlay--Automated-Football-Formation-Recognition/tree/sivp-replay-v1).

The project uses Ultralytics YOLOv8, ByteTrack, OpenCV, and scikit-learn. We thank Alfonso Secretaría Técnica for the [football-tactical dataset, version 4](https://universe.roboflow.com/alfonso-secretara-tcnica/football-tactical/dataset/4) on Roboflow Universe.

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Third-party datasets, software, and broadcast material have their own terms.
