# Scores every method in an experiment folder with the Stage 1 key loss, the same way for each. The clip list
# needs key_a and key_b columns.
#   .venv/bin/python scripts/score_key.py outputs/pilot
# Saves <folder>/key_scores.csv, one row per (method, clip, seed):
#   key_loss        key loss on the gap, with the target the guidance used
#   bars_on_target  share of bars whose most likely key is the target's

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE, read_clip_list  # noqa: E402
from thirddeck.guidance.losses import KAPPA, bar_chroma, key_log_probs, key_loss, key_target, n_bars  # noqa: E402

SCORE_COLUMNS = ["method", "clip_id", "seed", "key_loss", "bars_on_target"]


def main():
    parser = argparse.ArgumentParser(description="Score every method in an experiment folder with the key loss.")
    parser.add_argument("folder")
    parser.add_argument("--kappa", type=float, default=KAPPA)
    parser.add_argument("--schedule", choices=["step", "linear"], default="step")
    args = parser.parse_args()
    folder = Path(args.folder)

    scores = []
    for runs_path in sorted(folder.glob("*/runs.csv")):
        method = runs_path.parent.name
        clips = {row["clip_id"]: row for row in read_clip_list(runs_path.parent / "clips.csv")}
        with open(runs_path, newline="") as f:
            runs = list(csv.DictReader(f))
        for run in runs:
            clip = clips[run["clip_id"]]
            gap = load_audio(folder / run["wav"])[:, int(run["gap_start"]):int(run["gap_end"])]
            bpm_a, bpm_b = clip["bpm_a"], clip["bpm_b"]
            if run.get("bpm_a_madmom"):   # B1 plays the whole gap at its own tempo, as in eval/pipeline.py
                bpm_a = bpm_b = float(run["bpm_a_madmom"])
            bars = n_bars(gap.shape[1] / SAMPLE_RATE, bpm_a, bpm_b)
            target = key_target(clip["key_a"], clip["key_b"], bars, args.schedule)
            log_q = key_log_probs(bar_chroma(gap, bpm_a, bpm_b), args.kappa)
            scores.append({
                "method": method,
                "clip_id": run["clip_id"],
                "seed": run["seed"],
                "key_loss": round(float(key_loss(gap, target, bpm_a, bpm_b, args.kappa)), 4),
                "bars_on_target": round(float(np.mean(log_q.argmax(axis=1) == target.argmax(axis=1))), 3),
            })

    with open(folder / "key_scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        writer.writerows(scores)

    print(f"{'method':12s} {'clip':14s} {'runs':>4s} {'key loss':>8s} {'bars on target':>14s}")
    for method, clip_id in sorted({(s["method"], s["clip_id"]) for s in scores}):
        group = [s for s in scores if s["method"] == method and s["clip_id"] == clip_id]
        print(f"{method:12s} {clip_id:14s} {len(group):4d} {np.mean([s['key_loss'] for s in group]):8.3f} "
              f"{np.mean([s['bars_on_target'] for s in group]):14.2f}")
    print("saved", folder / "key_scores.csv")


if __name__ == "__main__":
    main()
