# Quick no-reference scores for tuning: dropout, beat F1 (madmom) and key accuracy (Essentia), the same
# functions evaluate.py uses, without PaSST or FAD. One row per run, then the mean per method.
# Run with the B1 venv, which has madmom and Essentia:
#   .venv-b1/bin/python scripts/score_quick.py outputs/cuda/val-beat-xi0.1

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE  # noqa: E402
from thirddeck.eval.metrics import beat_f_measure, dropout, target_beat_times  # noqa: E402
from thirddeck.eval.pipeline import (  # noqa: E402
    _key_bar_scores, _key_targets, _load_essentia, _load_madmom, _madmom_beats, _read_method)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    parser.add_argument("--no-key", action="store_true", help="skip key accuracy, it's the slow part")
    args = parser.parse_args()
    experiment = Path(args.experiment).resolve()
    madmom = _load_madmom()
    essentia = None if args.no_key else _load_essentia()

    rows = []
    for runs_path in sorted(experiment.glob("*/runs.csv")):
        method = runs_path.parent.name
        for item in _read_method(runs_path.parent, experiment):
            audio = load_audio(item["audio_path"])
            gap = audio[:, item["gap_start"]:item["gap_end"]]
            target = target_beat_times(gap.shape[1] / SAMPLE_RATE, item["bpm_a"], item["bpm_b"], item["n_beats"],
                                       constant_bpm=item["constant_bpm"])
            target = target[target < gap.shape[1] / SAMPLE_RATE]   # B1 gaps can be short
            row = {"method": method, "clip_id": item["run"]["clip_id"], "seed": item["run"]["seed"],
                   "cell": item["clip"].get("cell", ""),
                   "dropout": int(bool(dropout(gap, SAMPLE_RATE))),
                   "beat_f1": round(beat_f_measure(_madmom_beats(gap, madmom), target), 4)}
            if essentia is not None:
                item = {**item, "audio": audio, "gap": gap}
                correct, total = _key_bar_scores(item, essentia, _key_targets(item, essentia, 12.0))
                row["key_acc"] = round(correct / total, 4)
            rows.append(row)

    out = experiment / "quick_scores.csv"
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {out}")
    metrics = [name for name in ["dropout", "beat_f1", "key_acc"] if name in rows[0]]
    for method in sorted({row["method"] for row in rows}):
        mine = [row for row in rows if row["method"] == method]
        means = "  ".join(f"{name} {np.mean([row[name] for row in mine]):.3f}" for name in metrics)
        print(f"{method:24s} n={len(mine):3d}  {means}")


if __name__ == "__main__":
    main()
