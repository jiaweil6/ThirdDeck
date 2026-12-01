# Scores every method in an experiment folder with the Stage 1 loudness loss, the same way for each, so B2, A0
# and B2+loud can be compared clip for clip and seed for seed.
#
# Each output's threshold comes from its own context (the audio around its gap), minus --delta-db, the same rule
# the guidance uses. For every method so far that context is the original audio spliced back in, so it's the same
# for all of them; a method saved with splice=False would get its own. Use the --delta-db the guided run used.
# Unlike the loss, the score adds one last window that ends at the gap's end, so a dropout right before B counts.
#
# Run from the repo root with the venv from scripts/setup_sa3_mlx.sh (needs MLX, not SA3):
#   .venv/bin/python scripts/score_loudness.py outputs/pilot
# Saves <folder>/loudness_scores.csv, one row per (method, clip, seed):
#   loud_loss_db    loudness loss on the gap, in dB. 0 = no window below the threshold
#   windows_below   how many 400 ms windows of the gap are below the threshold
#   gap_level_db    RMS level of the gap minus RMS level of the context
# and prints the mean of each per method.

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE  # noqa: E402
from thirddeck.guidance.losses import DELTA_DB, WINDOW_SEC, loudness_db, loudness_threshold  # noqa: E402

SCORE_COLUMNS = ["method", "clip_id", "seed", "loud_loss_db", "windows_below", "gap_level_db"]


def rms_db(audio):
    return 20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-10)


def main():
    parser = argparse.ArgumentParser(description="Score every method in an experiment folder with the loudness loss.")
    parser.add_argument("folder", help="experiment folder, the --out of the run scripts")
    parser.add_argument("--delta-db", type=float, default=DELTA_DB,
                        help="threshold = context median loudness minus this many dB")
    args = parser.parse_args()
    folder = Path(args.folder)

    scores = []
    for runs_path in sorted(folder.glob("*/runs.csv")):
        method = runs_path.parent.name
        with open(runs_path, newline="") as f:
            runs = list(csv.DictReader(f))
        for run in runs:
            gap_start, gap_end = int(run["gap_start"]), int(run["gap_end"])
            audio = load_audio(folder / run["wav"])
            threshold_db = loudness_threshold(audio, gap_start, gap_end, args.delta_db)
            gap = audio[:, gap_start:gap_end]
            context = np.concatenate([audio[:, :gap_start], audio[:, gap_end:]], axis=1)
            windows = loudness_db(gap)
            window_len = int(WINDOW_SEC * SAMPLE_RATE)
            if gap.shape[1] % window_len:
                windows = np.append(windows, loudness_db(gap[:, -window_len:]))
            scores.append({
                "method": method,
                "clip_id": run["clip_id"],
                "seed": run["seed"],
                "loud_loss_db": round(float(np.mean(np.maximum(threshold_db - windows, 0.0))), 4),
                "windows_below": int(np.sum(windows < threshold_db)),
                "gap_level_db": round(float(rms_db(gap) - rms_db(context)), 2),
            })

    with open(folder / "loudness_scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        writer.writerows(scores)

    print(f"threshold = context median - {args.delta_db:g} dB")
    print(f"{'method':10s} {'runs':>4s} {'loss dB':>8s} {'windows below':>13s} {'gap level dB':>12s}")
    for method in sorted({score["method"] for score in scores}):
        group = [score for score in scores if score["method"] == method]
        print(f"{method:10s} {len(group):4d} {np.mean([s['loud_loss_db'] for s in group]):8.3f} "
              f"{np.mean([s['windows_below'] for s in group]):13.1f} {np.mean([s['gap_level_db'] for s in group]):12.1f}")
    print("saved", folder / "loudness_scores.csv")


if __name__ == "__main__":
    main()
