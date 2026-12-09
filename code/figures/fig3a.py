"""Figure 3a. Group delay by state."""

import matplotlib.pyplot as plt
import numpy as np

from preprocessing import load_trials
from figures.human import COLORS, MARKERS, estimates, interval
from figures.common import save


def main():
    trials = load_trials()
    stats = estimates()
    fig, ax = plt.subplots(figsize=(4.3, 2.5), layout="constrained")
    rng = np.random.default_rng(214)
    people = trials.groupby(["condition", "state", "participant_id"]).group_delay_s.mean()
    for arm, shift in zip("ABC", [0.24, 0.0, -0.24]):
        for y, state in [(1, "short"), (0, "long")]:
            values = people.loc[(arm, state)]
            ax.scatter(
                values,
                y + shift + rng.uniform(-0.07, 0.07, len(values)),
                s=5,
                color=COLORS[arm],
                alpha=0.16,
                edgecolors="none",
            )
            interval(ax, y + shift, stats.loc[(state + "_group_delay_s", arm)], COLORS[arm], MARKERS[arm])
        ax.plot([], [], MARKERS[arm], mfc="white", mec=COLORS[arm], label=arm)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    ax.set(
        xlim=(0, 15),
        xticks=range(0, 16, 3),
        yticks=[1, 0],
        yticklabels=["Short state", "Long state"],
        ylim=(-0.53, 1.53),
        xlabel="Mean group delay (s/trial)",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, "3a")
