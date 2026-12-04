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
A40 = "stage1/b0init_a40"
MODE = (MLX, "prompts_test")   # mode-prompt runs, paired with the laptop runs of the default prompt
L4 = "ditto/jamendo_l4"
DITTO = "DITTO+loud+key-kw0.1"
HYB = "hybrid/jamendo_l4"   # starts from B0 at sigma 0.3
S1_B0, DITTO_B0 = "B2+loud+key+B0init+s0.3", "DITTO+loud+key-kw0.1+B0init+s0.3"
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
    (GH200, "dropout", "B2+loud", "B2"), (GH200, "key_acc", "B2+loud+key", "B2+loud"),
    (GH200, "realism", "B2+loud+key", "B2+loud"), (GH200, "key_acc", "B2+loud+key+LoRA", "B2+LoRA"),
    (GH200, "dropout", "B2+loud+key+LoRA", "B2+loud+key"), (GH200, "beat_f1", "B2+loud+key+LoRA", "B2+loud+key"),
    (GH200, "key_acc", "B2+loud+key+LoRA", "B2+loud+key"), (GH200, "realism", "B2+loud+key+LoRA", "B2+loud+key"),
    (A40, "dropout", "B2+B0init", "B2"), (A40, "beat_f1", "B2+B0init", "B2"), (A40, "key_acc", "B2+B0init", "B2"),
    (A40, "realism", "B2+B0init", "B2"),
    (L4, "key_acc", DITTO, "B2+loud+key"), (L4, "madmom_bars", DITTO, "B2+loud+key"),
    (L4, "madmom_halves", DITTO, "B2+loud+key"), (L4, "realism", DITTO, "B2+loud+key"),
    (L4, "dropout", DITTO, "B2+loud+key"), (L4, "beat_f1", DITTO, "B2+loud+key"),
    (L4, "key_acc", DITTO, "B2"), (L4, "dropout", DITTO, "B2"),
    *[(MODE, m, a + "+mode", a) for a in ("B2", "B2+loud+key") for m in ("dropout", "beat_f1", "key_acc", "realism")],
    (HYB, "beat_f1", S1_B0, "B2+loud+key"), (HYB, "key_acc", S1_B0, "B2+loud+key"),
    (HYB, "realism", S1_B0, "B2+loud+key"),
    (HYB, "beat_f1", "B2+B0init+s0.3", "B0"), (HYB, "key_acc", "B2+B0init+s0.3", "B0"),
    (HYB, "key_acc", S1_B0, "B2+B0init+s0.3"), (HYB, "beat_f1", S1_B0, "B2+B0init+s0.3"),
    (HYB, "key_acc", DITTO_B0, S1_B0), (HYB, "beat_f1", DITTO_B0, S1_B0), (HYB, "madmom_halves", DITTO_B0, S1_B0),
    (HYB, "beat_f1", DITTO_B0, "B0"), (HYB, "key_acc", DITTO_B0, "B0"), (HYB, "madmom_halves", DITTO_B0, "B0"),
    (HYB, "madmom_bars", DITTO_B0, "B0"), (HYB, "realism", DITTO_B0, "B0"),
    (HYB, "key_acc", "B2+loud+key+B0init+s0.4", S1_B0), (HYB, "beat_f1", "B2+loud+key+B0init+s0.4", S1_B0),
    # the final method against the same start with no losses: what our losses add under DITTO
    *[(HYB, m, DITTO_B0, "B2+B0init+s0.3") for m in ("key_acc", "beat_f1", "madmom_bars", "realism")],
]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def scores(run, metric):
    """{method: {clip_id: [values over seeds]}} for one metric of one run (a folder, or a tuple of folders)."""
    folders = [RESULTS / r for r in ((run,) if isinstance(run, str) else run)]
    if metric == "realism":
        rows, column = [r for f in folders for r in read(f / "realism_scores.csv")], "realistic"
    elif metric.startswith("madmom"):
        rows = [r for f in folders for path in sorted(f.glob("madmom_key_scores_*.csv")) for r in read(path)]
        column = "madmom_halves_correct" if metric == "madmom_halves" else "madmom_key_accuracy"
    else:
        rows, column = [r for f in folders for r in read(f / "quick_scores.csv")], metric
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
        name = run if isinstance(run, str) else "+".join(run)
        rows.append({"run": name, "metric": metric, "method": m1, "minus": m0, "clips": n, "diff": round(diff, 4),
                     "lo": round(lo, 4), "hi": round(hi, 4), "clips_higher": up, "clips_lower": down})
        print(f"{name:22s} {metric:14s} {m1:18s} - {m0:13s} {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]  higher {up:2d} lower {down:2d}")
    with open(RESULTS / "paired_bootstrap.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", RESULTS / "paired_bootstrap.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
