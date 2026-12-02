# RQ2 by grid cell: beat F1 and key accuracy for B0 and the CUDA SA3 rows, from the committed score CSVs.
#   .venv/bin/python docs/final_executive_summary/figures/make_cells.py
# B0 has no SA3 in it, so its laptop scores sit beside the CUDA rows (Appendix C has the numbers).
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import paper_style as style  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results/stage1"
CELLS = ["tempo_near_key_near", "tempo_near_key_far", "tempo_far_key_near", "tempo_far_key_far"]
CELL_LABELS = ["tempo near\nkey near", "tempo near\nkey far", "tempo far\nkey near", "tempo far\nkey far"]
SERIES = [("jamendo_mlx", "B0", "B0 crossfade", style.METHODS["B0"]),
          ("jamendo_cuda", "B2", "B2", style.METHODS["B2"]),
          ("jamendo_cuda", "B2+loud+key", "+ loud + key", style.METHODS["guided"]),
          ("jamendo_cuda", "B2+loud+key+beat", "+ loud + key + beat", style.METHODS["guided+beat"])]
PANELS = [("beat_f1", "beat F1"), ("key_acc", "key accuracy")]


def cell_means(run, method, metric):
    rows = [r for r in csv.DictReader(open(RESULTS / run / "quick_scores.csv"))
            if r["method"] == method and r[metric] not in ("", "nan")]
    return [np.mean([float(r[metric]) for r in rows if r["cell"] == cell]) for cell in CELLS]


style.apply()
plt.rcParams["hatch.color"] = "white"
plt.rcParams["hatch.linewidth"] = 1.1
fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.15), sharex=True)
width = 0.19
x = np.arange(len(CELLS))
for ax, (metric, ylabel) in zip(axes, PANELS):
    for i, (run, method, label, color) in enumerate(SERIES):
        hatch = "///" if method.endswith("beat") else None   # same teal as + loud + key, told apart by texture
        edge = style.MUTED if method == "B0" else "white"        # the light cream bar needs an edge
        ax.bar(x + (i - 1.5) * width, cell_means(run, method, metric), width * 0.86, color=color, label=label,
               hatch=hatch, edgecolor=edge, linewidth=0.5 if method == "B0" else 0, zorder=2)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    style.clean(ax, grid_axis="y")
axes[1].set_xticks(x, CELL_LABELS)
axes[1].tick_params(axis="x", colors=style.INK)
axes[0].legend(ncol=4, frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               handlelength=1, columnspacing=0.8)
fig.tight_layout(pad=0.2, h_pad=0.9)
fig.savefig(HERE / "cells.pdf")
