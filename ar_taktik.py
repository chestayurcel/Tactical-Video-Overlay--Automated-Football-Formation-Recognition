"""Temporal memory (Algorithm 1) and optional video entry point for SIVP."""

import argparse
import math
from pathlib import Path


DEFAULT_SECONDS = 4
DEFAULT_WEIGHTS = "runs/detect/runs/detect/Hasil_Finetune/Model_Dengan_Wasit-3/weights/best.pt"
VIDEO_INPUTS = {"primary": "video_utama.mp4", "sngs-009": "datasets/soccernet/SNGS-009.mp4"}
VALID_FORMATIONS = {
    (3, 3, 4), (3, 4, 3), (3, 5, 2), (3, 6, 1),
    (4, 2, 4), (4, 3, 3), (4, 4, 2), (4, 5, 1),
    (5, 2, 3), (5, 3, 2), (5, 4, 1),
}


class TemporalMemory:
    """State machine memori temporal (Algoritma 1 pada paper)."""
    def __init__(self, t_max):
        if not isinstance(t_max, int) or t_max < 1:
            raise ValueError('A positive integer frame limit is required')
        self.label = None
        self.pernah_valid = False
        self.tau = 0
        self.t_max = t_max
        self.status = 'init'

    def update(self, kandidat, total):
        valid = (total == 10) and (kandidat is not None) and (kandidat in VALID_FORMATIONS)
        if valid:
            berubah = (kandidat != self.label)
            self.label = kandidat
            self.pernah_valid = True
            self.tau = 0
            self.status = 'update' if berubah else 'hold'
        else:
            self.tau += 1
            if self.pernah_valid and self.tau >= self.t_max:
                self.label = None
                self.status = 'unknown'
            elif not self.pernah_valid:
                self.status = 'init'
            else:
                self.status = 'latch'
        return self.status

    def text(self):
        if self.label is not None:
            return "Formasi: " + "-".join(str(n) for n in self.label)
        if self.pernah_valid:
            return "Formasi: ---"
        return "Formasi: Menghitung..."


def timeout_frames(fps, seconds=DEFAULT_SECONDS):
    """The timeout is reached on the first invalid frame at or past the limit."""
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("FPS and timeout must be finite and positive")
    return math.ceil(fps * seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=VIDEO_INPUTS, default="primary")
    parser.add_argument("--video", type=Path, help="Override the input for the selected profile")
    parser.add_argument("--weights", type=Path, default=Path(DEFAULT_WEIGHTS))
    parser.add_argument("--timeout-seconds", type=int, choices=range(1, 6), default=DEFAULT_SECONDS)
    parser.add_argument("--output-dir", type=Path, help="Directory for the AVI and per-frame CSV")
    parser.add_argument("--log-only", action="store_true", help="Write the CSV without encoding an AVI")
    parser.add_argument("--limit", type=int, help="Only process the first N frames for a smoke test")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    video = args.video or Path(VIDEO_INPUTS[args.profile])
    for path in [video, args.weights]:
        if not path.is_file():
            parser.error(f"Missing file: {path}. To replay the paper, use replay_esm.py instead.")
    out = args.output_dir or Path("runs/overlay") / f"{args.profile}_{args.timeout_seconds}s"
    if any((out / f).exists() for f in ("tactical_formation.avi", "log_formasi_per_frame.csv")):
        parser.error("Existing output would be overwritten. Choose another --output-dir.")
    # Keep archived replay and --help usable on machines without a vision stack.
    from video_pipeline import run

    def make_memory(fps):
        return TemporalMemory(timeout_frames(fps, args.timeout_seconds))

    run(video, args.weights, out, args.profile == "sngs-009", make_memory, args.limit, args.log_only)


if __name__ == "__main__":
    main()
