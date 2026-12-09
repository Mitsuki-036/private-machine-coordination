"""Figure 3d. Sources of the group delay difference."""

import matplotlib.pyplot as plt
import numpy as np

from figures.human import estimates, interval
from figures.common import save


def main():
    stats = estimates()
    metrics = ["long_go_s", "extra_delay_s", "short_wait_s", "group_delay_s"]
    labels = ["Long-state Go", "Extra execution", "Short-state Wait"]
    y = np.array([3.1, 2.25, 1.4, 0.05])
    fig, ax = plt.subplots(figsize=(4.5, 2.45), layout="constrained")
    ax.axvline(0, color=".6", ls="--", lw=0.7)
    for height, metric in zip(y, metrics):
        interval(ax, height, stats.loc[(metric, "C-B")], "#4C5669", "o")
    ax.set(
        yticks=y,
        yticklabels=labels + ["Group total"],
        xlim=(-0.7, 0.33),
        xticks=[-0.6, -0.3, 0, 0.3],
        xlabel="C − B (s/trial)",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, "3d")
