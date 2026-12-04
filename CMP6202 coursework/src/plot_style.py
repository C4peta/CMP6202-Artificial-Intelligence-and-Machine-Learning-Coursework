import matplotlib
matplotlib.use("Agg")          # write PNGs without needing a display window
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"
CLASS_COLOURS = {0: BLUE, 1: ORANGE}
CLASS_NAMES = {0: "Declined (0)", 1: "Accepted (1)"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
