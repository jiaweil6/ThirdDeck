# The key loss at work on one clip: per-bar key probabilities of G without and with the key loss, as the loss's own
# differentiable key detector hears them (its settings from the run's settings.json). On this clip Essentia, the
# metric's detector, hears 1 -> 3 of 8 bars on target and madmom 0 -> 0, about the median Essentia gain.
# Reads the laptop runs in outputs/mlx/jamendo (git-ignored).
#   .venv/bin/python docs/final_executive_summary/figures/make_key_handoff.py
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import paper_style as style  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_DIR = HERE.parents[2]
sys.path.insert(0, str(REPO_DIR))
from thirddeck.audio import load_audio  # noqa: E402
from thirddeck.data.clips import SAMPLE_RATE, read_clip_list  # noqa: E402
from thirddeck.guidance.losses import bar_chroma, key_log_probs, key_target, n_bars  # noqa: E402

CLIP, SEED = "tempo_near_key_far_02_full", "0"
RUNS = REPO_DIR / "outputs/mlx/jamendo"
PANELS = [("B2", "B2"), ("B2+loud+key", "B2 + loud + key")]
# key index: 0-11 major, 12-23 minor; rows are the keys either run lands on, in circle-of-fifths order
ROWS = [(9, "A major"), (2, "D major"), (12, "C minor"), (3, "E$\\flat$ major"), (10, "B$\\flat$ major"),
        (8, "A$\\flat$ major"), (1, "D$\\flat$ major")]
GRAYS = LinearSegmentedColormap.from_list("gen", ["#ffffff", style.GEN, style.SONG_A])   # palette lavender to indigo


def key_probs(method):
    clip = {r["clip_id"]: r for r in read_clip_list(RUNS / method / "clips.csv")}[CLIP]
    run = next(r for r in csv.DictReader(open(RUNS / method / "runs.csv")) if r["clip_id"] == CLIP and r["seed"] == SEED)
    gap = load_audio(RUNS / run["wav"])[:, int(run["gap_start"]):int(run["gap_end"])]
    bars = n_bars(gap.shape[1] / SAMPLE_RATE, clip["bpm_a"], clip["bpm_b"])
    target = key_target(clip["key_a"], clip["key_b"], bars, "step").argmax(axis=1)
    settings = json.load(open(RUNS / "B2+loud+key" / "settings.json"))   # the loss's own detector, as key_loss runs it
    chroma = bar_chroma(gap, clip["bpm_a"], clip["bpm_b"], settings["key_low_hz"], settings["key_smooth"])
    probs = np.exp(key_log_probs(chroma, settings["kappa"], threshold=not settings["key_smooth"]))
    return probs, target


style.apply()
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.8), sharey=True)
rows = [k for k, _ in ROWS]
for ax, (method, title) in zip(axes, PANELS):
    probs, target = key_probs(method)
    assert set(target) <= set(rows) and set(probs.argmax(axis=1)) <= set(rows), "a run lands on a key not shown"
    ax.imshow(probs[:, rows].T, cmap=GRAYS, vmin=0, vmax=1, aspect="auto")
    for bar, key in enumerate(target):   # the target the guidance aims for: A's key for 4 bars, then B's
        ax.add_patch(Rectangle((bar - 0.5, rows.index(key) - 0.5), 1, 1, fill=False, ec=style.GUIDE, lw=1.4))
    on_target = int((probs.argmax(axis=1) == target).sum())
    ax.set_title(f"{title}\n{on_target} of 8 bars on target", fontsize=7, color=style.INK, pad=3, linespacing=1.3)
    ax.set_xticks(range(8), [str(b + 1) for b in range(8)])
    ax.set_xlabel("bar of $G$")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
axes[0].set_yticks(range(len(ROWS)), [name for _, name in ROWS])
axes[0].tick_params(axis="y", colors=style.INK)
fig.tight_layout(pad=0.2, w_pad=0.6)
fig.savefig(HERE / "key_handoff.pdf")
