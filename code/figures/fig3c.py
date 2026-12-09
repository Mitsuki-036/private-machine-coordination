"""Figure 3c. Behavioural decomposition of excess delay."""

import matplotlib.pyplot as plt
import numpy as np

from figures.human import COLORS, estimates
from figures.common import save


def main():
    stats = estimates()
    metrics = ["long_go_s", "extra_delay_s", "short_wait_s", "group_delay_s"]
    labels = ["Long-state Go", "Extra execution", "Short-state Wait"]
    y = np.array([3.1, 2.25, 1.4, 0.05])
    fig, ax = plt.subplots(figsize=(4.5, 2.7), layout="constrained")
    for arm, offset in [("B", 0.14), ("C", -0.14)]:
        rows = stats.xs(arm, level="group").loc[metrics, ["estimate", "low", "high"]].copy()
        rows.loc["group_delay_s"] -= 6.075  # Total excess over the design-weighted ideal entry benchmark.
        ax.barh(y + offset, rows.estimate, height=0.23, color=COLORS[arm], label=arm)
        ax.hlines(y + offset, rows.low, rows.high, color=".15", lw=1.3)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    ax.set(yticks=y, yticklabels=labels + ["Total excess"], xlim=(0, 2.5), xlabel="Excess delay (s/trial)")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "3c")
