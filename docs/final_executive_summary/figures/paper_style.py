# Colors and type shared by the matplotlib figures, matching the TikZ figures (task.tex, method.tex, arch.tex).
# Every color is from the paper's 8-color palette; text and thin rules stay neutral for legibility.
import matplotlib.pyplot as plt

INK, MUTED, RULE = "#1d1c22", "#66646f", "#bdbbc6"
PALETTE = ["#f5ddb5", "#f5ccbc", "#f5b5bf", "#cea2b5", "#9a9ab9", "#728ab9", "#56669e", "#50b9ae"]
SONG_A, SONG_B, GEN = "#56669e", "#cea2b5", "#9a9ab9"     # song A, song B, the generated transition G
GUIDE, FROZEN, TRAINED = "#50b9ae", "#728ab9", "#f5b5bf"  # our guidance, frozen SA3, the trained LoRA
# bar colors follow the roles: B2 is frozen SA3 (blue), the guided rows are ours (teal, +beat hatched), and B0, which
# has no model, is the cream fill with an ink edge. The pastel palette misses the validator's chroma floor, and blue vs
# teal sits just under its normal-vision floor (14.2 < 15) while passing color-blind separation; the hatch, the edge
# and Appendix C's table are the second cues
CREAM = "#f5ddb5"
METHODS = {"B0": CREAM, "B2": FROZEN, "guided": GUIDE, "guided+beat": GUIDE}


def apply():
    plt.rcParams.update({
        "font.family": "Helvetica", "font.size": 7, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.5,
        "pdf.fonttype": 42,   # embed TrueType so the PDF text stays text
    })


def clean(ax, grid_axis=None):
    """No box, no ticks, a light grid on grid_axis ("x" or "y") if given."""
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=RULE, lw=0.4, alpha=0.7, zorder=0)
