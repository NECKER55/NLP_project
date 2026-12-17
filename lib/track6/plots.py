"""Shared look of the static figures (light background, for the paper)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated as a set, color-blind safe
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "axes.titlesize": 9.5, "axes.titlelocation": "left", "savefig.bbox": "tight"})


def curve(ax, x, mean, low, high, color, label, style="-"):
    """A line with its 95% band."""
    ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, mean, style, color=color, linewidth=2, label=label)


def layer_axis(ax, label="VLM layer"):
    """Layer axis with the pre-registered early (0-9) and late (18-27) blocks marked by vertical lines."""
    for x in (9.5, 17.5):
        ax.axvline(x, color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_xticks([0, 5, 10, 15, 20, 27])
    ax.set_xlim(-0.5, 27.5)
    ax.set_xlabel(label)


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=180)
    plt.close(fig)
