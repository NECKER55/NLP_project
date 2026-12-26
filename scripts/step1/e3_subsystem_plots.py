"""Plot the E3 action-distance results for arms/hands and locomotion.

    source env.sh
    python scripts/step1/e3_subsystem_plots.py

Reads the aggregated E3 summary, so it does not rerun the model.
"""

import json
from pathlib import Path

import numpy as np

from track6.plots import BLUE, MUTED, ORANGE, curve, plt, save

RESULTS = Path("results/step1")
PARTS = (
    ("l2/arms_hands", BLUE, "Arms and hands"),
    ("l2/locomotion", ORANGE, "Locomotion"),
)


def main() -> None:
    summary = json.loads((RESULTS / "e3_summary.json").read_text())
    windows = summary["windows"]
    x = np.arange(len(windows))

    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    for metric, color, label in PARTS:
        values = np.array([summary["metrics"][metric]["D_skip"][window] for window in windows])
        curve(ax, x, *values.T, color, label, "o-")
    ax.set_xticks(x, windows)
    ax.set_xlabel("VLM layers skipped")
    ax.set_ylabel("Action distance (L2/RMS)")
    ax.set_title("E3 skip effect by action subsystem")
    ax.legend()
    save(fig, RESULTS / "e3_subsystems")

    ratios = (
        ("Late / early", "late_over_early"),
        ("L24-27 / early", "L24-27_over_early"),
    )
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    width = 0.28
    offsets = (-width / 2, width / 2)
    for (metric, color, label), offset in zip(PARTS, offsets):
        for group, (_, key) in enumerate(ratios):
            estimate, low, high = summary["metrics"][metric][key]
            x_pos = group + offset
            ax.bar(x_pos, estimate, width, color=color, label=label if group == 0 else None)
            ax.errorbar(
                x_pos,
                estimate,
                [[estimate - low], [high - estimate]],
                fmt="none",
                ecolor=MUTED,
                elinewidth=1,
                capsize=3,
            )
    ax.hlines(0.1, -0.4, 0.4, color=MUTED, linestyle="--", linewidth=1)
    ax.text(0.42, 0.1, "H2 threshold (late/early only)", va="center", fontsize=7)
    ax.set_xticks(np.arange(len(ratios)), [label for label, _ in ratios])
    ax.set_ylabel("Distance ratio")
    ax.set_title("Relative persistence of skip effects")
    ax.set_ylim(0, 0.95)
    ax.legend()
    save(fig, RESULTS / "e3_subsystems_ratios")


if __name__ == "__main__":
    main()
