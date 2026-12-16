"""Recompute both clips from the SIVP Online Resource 1 ZIP without video inference."""

import argparse
import csv
from collections import Counter
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

from ar_taktik import DEFAULT_SECONDS
from evaluate_formation import dekat, replay_candidates, report
from transition_metrics import evaluasi_stabilitas

# Name, file prefix, frames, fps, offset from local to source frame, L1/L2/L3 counts.
CLIPS = [
    ("Primary", "primary", 3670, 30, 0, (1223, 35, 742)),
    ("SNGS-009", "SNGS-009", 621, 25, 19, (26, 61, 327)),
]


def require(ok, context):
    if not ok:
        raise ValueError(context)


def rows(archive, name):
    return csv.DictReader(StringIO(archive.read(name).decode("utf-8-sig")))


def keyed(archive, name, offset):
    out = {}
    for row in rows(archive, name):
        key = int(row["frame"]), int(row["team_id"])
        require(key not in out and key[1] in (0, 1), (name, key))
        require(int(row["source_frame"]) == key[0] + offset, ("source frame", key))
        out[key] = row
    return dict(sorted(out.items()))


def triple(value):
    if not value:
        return None
    form = tuple(map(int, value.split("-")))
    require(len(form) == 3 and min(form) >= 0, value)
    return form


def load(archive, prefix, size, offset, counts):
    pred = keyed(archive, prefix + "_predictions.csv", offset)
    ann = keyed(archive, prefix + "_annotations.csv", offset)
    require(set(pred) == {(i, t) for i in range(1, size + 1) for t in (0, 1)}, prefix)
    require(ann.keys() <= pred.keys() and all((i, 1-t) in ann for i, t in ann), prefix)
    require(Counter(a["category"] for a in ann.values()) ==
            dict(zip(("L1", "L2", "L3"), counts)), "Unexpected annotation counts")
    candidates = {}
    for key, row in pred.items():
        n, form = int(row["n_outfield"]), triple(row["candidate"])
        require(n >= 0 and (form is None or sum(form) == n), ("outfield count", key))
        candidates[key] = n, form
    for key, row in ann.items():
        form = triple(row["formation"])
        require(form is None if row["category"] == "L3" else form and sum(form) == 10, key)
    return candidates, pred, ann


def check_predictions(pred, outputs):
    run = [0, 0]
    for key, row in pred.items():
        t = key[1]
        valid = outputs[0][0][key]
        require(valid == triple(row["validation_only"]), ("validation", key))
        run[t] = 0 if valid else run[t] + 1
        require(run[t] == int(row["invalid_run_frames"]), ("invalid run", key))
        for seconds in (4, 5):
            labels, states = outputs[seconds]
            require((labels[key], states[key]) == (triple(row[f"memory_{seconds}s"]),
                    row[f"status_{seconds}s"]), ("memory", seconds, key))


def pct(num, denom):
    return round(100 * num / denom, 2) if denom else ""


def display_events(gt, labels):
    """Use every frame step between adjacent equal, eligible annotations."""
    stable = evaluasi_stabilitas(gt, labels)
    visible, switches = set(), set()
    appearances = disappearances = 0
    for interval in stable["rincian"]:
        t = interval["team_id"]
        for f in range(interval["frame_awal"] + 1, interval["frame_akhir"] + 1):
            a, b = labels[f-1, t], labels[f, t]
            if a and b:
                visible.add((f, t))
                if a != b:
                    switches.add((f, t))
            elif b:
                appearances += 1
            elif a:
                disappearances += 1
    gaps = appearances + disappearances
    require(gaps + len(switches) == stable["ULCR_jumlah_perubahan"], "Change breakdown")
    metrics = dict(eligible_steps=stable["ULCR_jumlah_interval_bingkai"],
                   label_appearances=appearances, label_disappearances=disappearances,
                   changes_to_or_from_abstention=gaps, direct_switches=len(switches),
                   total_changes=gaps + len(switches), ulcr_per_100_steps=stable["ULCR_per100fr"],
                   both_frames_labeled_steps=len(visible))
    return metrics, visible, switches


def score(gt, labels, states):
    # Only eligible annotations enter history. Gaps do not erase earlier labels.
    seen = [set(), set()]
    exact, near, stale, shown = set(), set(), set(), set()
    for key in sorted(gt):
        g, p = gt[key], labels[key]
        if g is None:
            continue
        if p:
            shown.add(key)
            if p == g:
                exact.add(key)
            elif p in seen[key[1]]:
                stale.add(key)
            if dekat(p, g):
                near.add(key)
        seen[key[1]].add(g)
    n = sum(g is not None for g in gt.values())
    held = sum(states[key] == "latch" for key in stale)
    metrics = dict(evaluable_pairs=n, covered=len(shown), coverage_pct=pct(len(shown), n),
                   exact_matches=len(exact), exact_pct=pct(len(exact), n),
                   exact_among_covered_pct=pct(len(exact), len(shown)),
                   within_one_player=len(near), within_one_player_pct=pct(len(near), n),
                   stale=len(stale), stale_pct=pct(len(stale), n),
                   stale_among_covered_pct=pct(len(stale), len(shown)),
                   stale_in_latch=held, stale_from_current_candidate=len(stale)-held)
    return metrics, shown, exact, stale, near


def primary_breakdown(gt, pred, labels, states, stale):
    counts = Counter()
    for k, g in gt.items():
        if g is None:
            continue
        p = labels[k]
        outcome = ("exact" if p == g else "abstain" if not p else
                   "reversed" if p == g[::-1] else "stale" if k in stale else
                   "shift" if dekat(p, g) else "other")
        counts[outcome] += 1
    print("Table 2:", dict(counts))
    print("Table 3: invalid frames, pairs, exact, stale")
    for lo, hi in [(1, 30), (31, 90), (91, 119)]:
        group = {k for k, g in gt.items() if g and states[k] == "latch"
                 and lo <= int(pred[k]["invalid_run_frames"]) <= hi}
        print(f"  {lo}-{hi}", len(group), sum(labels[k] == gt[k] for k in group), len(group & stale))


def replay(archive, spec, output):
    clip, prefix, size, fps, shift, counts = spec
    candidates, pred, ann = load(archive, prefix, size, shift, counts)
    # Each timeout starts with two fresh memories. Replay before sampling.
    outputs = {s: replay_candidates(candidates, fps, s) for s in range(6)}
    check_predictions(pred, outputs)
    if clip == "Primary":
        raw = {k: form for k, (_, form) in candidates.items()}
        outputs[-1] = raw, dict.fromkeys(raw, "raw")
    timeout_rows, display_rows = [], []
    for subset in ("L1+L2", "L1"):
        gt = {k: triple(a["formation"]) if a["category"] in subset.split("+") else None
              for k, a in ann.items()}
        if clip == "Primary" and subset == "L1+L2" and output:
            report(candidates, gt, output)
        _, baseline, baseline_switches = display_events(gt, outputs[0][0])
        previous = set()
        for seconds, (labels, states) in sorted(outputs.items()):
            mode = "instantaneous" if seconds < 0 else "validation_only" if seconds == 0 else "memory"
            summary, shown, exact, stale, near = score(gt, labels, states)
            changes, visible, switches = display_events(gt, labels)
            common = visible & baseline
            require(baseline == common and switches & common == baseline_switches,
                    ("Unexpected switch on a shared step", clip, subset, mode))
            if seconds >= 0:
                timeout_rows.append(dict(clip=clip, annotation_subset=subset, fps=fps,
                    timeout_s=seconds, timeout_frames=seconds * fps, **summary,
                    label_changes=changes["total_changes"], eligible_frame_steps=changes["eligible_steps"],
                    ulcr_per_100_steps=changes["ulcr_per_100_steps"]))
            if seconds > 0:
                require(previous <= shown, "Longer timeout lost an available label")
                extra = shown - previous
                added = (len(extra), len(extra & exact), len(extra & stale), len(extra & near))
            else:
                added = ("",) * 4
            previous = shown
            display_rows.append(dict(clip=clip, annotation_subset=subset, mode=mode,
                timeout_s=seconds if seconds > 0 else "", **changes,
                common_steps_with_validation=len(common), direct_switches_on_common_steps=len(switches & common),
                added_displays=added[0], added_exact=added[1], added_stale=added[2], added_within_one_player=added[3]))
            if seconds in (-1, 0, DEFAULT_SECONDS):
                print(clip, subset, mode, "covered/exact/near/stale:", len(shown), len(exact),
                      len(near), len(stale), "gaps/switches:", changes["changes_to_or_from_abstention"],
                      len(switches), "shared steps:", len(common))
            if seconds == DEFAULT_SECONDS and clip == "Primary" and subset == "L1+L2":
                primary_breakdown(gt, pred, labels, states, stale)
    return timeout_rows, display_rows


def verify(expected, computed, keys):
    """Compare every field, independent of CSV row order and decimal formatting."""
    index = {}
    for row in expected:
        key = tuple(row[k] for k in keys)
        require(key not in index, ("Duplicate row", key))
        index[key] = row
    for result in computed:
        key = tuple(str(result[k]) for k in keys)
        reference = index.pop(key, None)
        require(reference is not None and reference.keys() == result.keys(), ("Missing row or field", key))
        for column, value in result.items():
            cell = reference[column]
            require(cell == value if isinstance(value, str) else cell and float(cell) == value,
                    (key, column, cell, value))
    require(not index, "Unexpected extra rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to ESM_1.zip")
    parser.add_argument("--out-dir", type=Path, help="Also write regenerated summaries and primary diagnostics")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        require(archive.testzip() is None, "Invalid archive checksum")
        sensitivity, changes = [], []
        for spec in CLIPS:
            a, b = replay(archive, spec, args.out_dir)
            sensitivity.extend(a)
            changes.extend(b)
        for name, data, keys in [
            ("timeout_results.csv", sensitivity, ("clip", "annotation_subset", "timeout_s")),
            ("display_changes.csv", changes, ("clip", "annotation_subset", "mode", "timeout_s")),
        ]:
            verify(rows(archive, name), data, keys)
            if args.out_dir:
                with (args.out_dir / name).open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(data)
    print(f"PASS: {len(sensitivity)} sensitivity rows, {len(changes)} display rows, "
          "validation, invalid runs and 4 s / 5 s labels and states match Online Resource 1.")


if __name__ == "__main__":
    main()
