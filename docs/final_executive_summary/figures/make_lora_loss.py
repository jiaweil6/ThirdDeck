# Training loss on the transition for the two Stage 2 LoRA runs, from Lightning's logs in results/stage2.
#   .venv/bin/python docs/final_executive_summary/figures/make_lora_loss.py
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import paper_style as style  # noqa: E402

HERE = Path(__file__).resolve().parent
LOGS = HERE.parents[2] / "results/stage2/jamendo_gh200/training"
RUNS = [("run1_metrics.csv", "run 1, lr $10^{-4}$", style.GEN, 0.9),
        ("run2_metrics.csv", "run 2, lr $3{\\times}10^{-4}$, no reference songs (reported)", style.TRAINED, 1.3)]

style.apply()
fig, ax = plt.subplots(figsize=(3.3, 1.6))
for name, label, color, lw in RUNS:
    rows = [r for r in csv.DictReader(open(LOGS / name)) if r["train/mse_signal"]]
    ax.plot([int(r["step"]) for r in rows], [float(r["train/mse_signal"]) for r in rows], color=color, lw=lw,
            label=label)
ax.set_xlabel("training step")
ax.set_ylabel("loss on $G$")
ax.set_ylim(0.42, 0.70)
style.clean(ax, grid_axis="y")
ax.legend(frameon=False, fontsize=6.5, loc="lower left")
fig.tight_layout(pad=0.2)
fig.savefig(HERE / "lora_loss.pdf")
