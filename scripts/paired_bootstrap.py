# Every paired comparison quoted in the final summary, from the committed score CSVs in results/, with a fixed seed
# so the intervals are reproducible:
#   .venv/bin/python scripts/paired_bootstrap.py            # prints the table, writes results/paired_bootstrap.csv
# Pairing as in the summary: per clip, average each method over its seeds, take the difference, then resample the
# 40 clips with replacement. Methods with one seed (B0, B1) pair with the seed mean of the other method.
import csv
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS = REPO_DIR / "results"
N_BOOT, SEED = 10000, 0

MLX, CUDA, GH200 = "stage1/jamendo_mlx", "stage1/jamendo_cuda", "stage2/jamendo_gh200"
# (run, metric, method, minus this method)
COMPARISONS = [
    (MLX, "dropout", "B2+loud", "B2"), (MLX, "beat_f1", "B2+loud", "B2"), (MLX, "key_acc", "B2+loud", "B2"),
    (MLX, "realism", "B2+loud", "B2"),
    (MLX, "key_acc", "B2+loud+key", "B2+loud"), (MLX, "beat_f1", "B2+loud+key", "B2+loud"),
    (MLX, "realism", "B2+loud+key", "B2+loud"), (MLX, "dropout", "B2+loud+key", "B2+loud"),
    (MLX, "realism", "B2", "B0"), (MLX, "dropout", "A0", "B2"),
    (MLX, "madmom_halves", "B2+loud+key", "B2+loud"), (MLX, "madmom_bars", "B2+loud+key", "B2+loud"),
    (CUDA, "dropout", "B2+loud", "B2"), (CUDA, "key_acc", "B2+loud+key", "B2+loud"),
    (CUDA, "dropout", "B2+loud+key", "B2"), (CUDA, "realism", "B2+loud+key", "B2+loud"),
    (CUDA, "beat_f1", "B2+loud+key+beat", "B2+loud+key"), (CUDA, "key_acc", "B2+loud+key+beat", "B2+loud+key"),
    (CUDA, "realism", "B2+loud+key+beat", "B2+loud+key"), (CUDA, "dropout", "B2+loud+key+beat", "B2+loud+key"),
    (GH200, "dropout", "B2+LoRA", "B2"), (GH200, "beat_f1", "B2+LoRA", "B2"), (GH200, "key_acc", "B2+LoRA", "B2"),
    (GH200, "realism", "B2+LoRA", "B2"),
]
MADMOM_FILES = {"B2": "madmom_key_scores_B2.csv", "B2+loud": "madmom_key_scores_B2ploud.csv",
                "B2+loud+key": "madmom_key_scores_B2ploudpkey.csv"}


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def scores(run, metric):
    """{method: {clip_id: [values over seeds]}} for one metric of one run."""
    folder = RESULTS / run
    if metric == "realism":
        rows, column = read(folder / "realism_scores.csv"), "realistic"
    elif metric.startswith("madmom"):
        rows = [r for name in MADMOM_FILES.values() for r in read(folder / name)]
        column = "madmom_halves_correct" if metric == "madmom_halves" else "madmom_key_accuracy"
    else:
        rows, column = read(folder / "quick_scores.csv"), metric
    out = {}
    for r in rows:
        if r[column] in ("", "nan"):
            continue
        value = float(r[column] in ("True", "1")) if column == "realistic" else float(r[column])
        if metric == "madmom_halves":
            value /= 2   # halves correct out of 2 -> share
        out.setdefault(r["method"], {}).setdefault(r["clip_id"], []).append(value)
    return out


def paired_bootstrap(a, b, rng):
    """a, b: {clip: [values]}. Returns mean difference, 95% interval, clips higher, clips lower."""
    clips = sorted(set(a) & set(b))
    d = np.array([np.mean(a[c]) - np.mean(b[c]) for c in clips])
    boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d.mean(), lo, hi, int((d > 0).sum()), int((d < 0).sum()), len(clips)


def main():
    rows = []
    for run, metric, m1, m0 in COMPARISONS:
        s = scores(run, metric)
        diff, lo, hi, up, down, n = paired_bootstrap(s[m1], s[m0], np.random.default_rng(SEED))
        rows.append({"run": run, "metric": metric, "method": m1, "minus": m0, "clips": n, "diff": round(diff, 4),
                     "lo": round(lo, 4), "hi": round(hi, 4), "clips_higher": up, "clips_lower": down})
        print(f"{run:22s} {metric:14s} {m1:18s} - {m0:13s} {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]  higher {up:2d} lower {down:2d}")
    with open(RESULTS / "paired_bootstrap.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", RESULTS / "paired_bootstrap.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
