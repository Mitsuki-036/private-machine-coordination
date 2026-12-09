"""Figure 3b. Conditional choices and individual variation."""

import matplotlib.pyplot as plt
import numpy as np

from preprocessing import load_trials
from figures.human import COLORS, MARKERS, estimates
from figures.common import save


def main():
    trials = load_trials()
    stats = estimates()
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.3, 2.65), width_ratios=[1.45, 1], layout="constrained")
    rates = (
        100
        * trials.loc[(~trials.short) & trials.condition.isin(["B", "C"])]
        .groupby(["condition", "participant_id"])
        .go.mean()
    )
    bands = (rates / 3).round().astype(int)
    peak = bands.groupby(level="condition").value_counts().max()
    rng = np.random.default_rng(128)
    for x, arm in enumerate("BC"):
        short = stats.loc[("short_go_pct", arm)]
        long_wait = stats.loc[("long_wait_pct", arm)]
        points = [short.estimate, 100 - long_wait.estimate]
        errors = [
            [short.estimate - short.low, long_wait.high - long_wait.estimate],
            [short.high - short.estimate, long_wait.estimate - long_wait.low],
        ]
        left.errorbar(
            np.array([0, 1]) + (x - 0.5) * 0.044,
            points,
            yerr=errors,
            fmt=MARKERS[arm] + "-",
            color=COLORS[arm],
            mfc="white",
            label=arm,
        )
        values = rates.loc[arm].to_numpy()
        offsets = np.zeros(len(values))
        display = values.copy()
        # Stagger ties at zero and 100 so every participant has a visible dot.
        for band in np.unique(bands.loc[arm]):
            idx = np.flatnonzero(bands.loc[arm].to_numpy() == band)
            width = 0.42 * np.sqrt(len(idx) / peak)
            if len(idx) > 1:
                offsets[idx] = rng.permutation(np.linspace(-width, width, len(idx)))
        for boundary in [0, 100]:
            idx = np.flatnonzero(values == boundary)
            if len(idx) < 2:
                continue
            width = 0.42 * np.sqrt(len(idx) / peak)
            capacity = max(2, int(2 * width / 0.04) + 1)
            rows = np.array_split(idx, int(np.ceil(len(idx) / capacity)))
            for j, indices in enumerate(rows):
                offsets[indices] = (
                    0.04 * (np.arange(len(indices)) - (len(indices) - 1) / 2) + 0.01 * (-1) ** j
                )
                display[indices] += 1.52 * (j - (len(rows) - 1) / 2)
        right.scatter(x + offsets, display, s=4, c=COLORS[arm], alpha=0.64, edgecolors="none")
    left.set(
        xticks=[0, 1],
        xticklabels=["AV1 first", "AV2 first"],
        ylim=(-3, 104),
        xlim=(-0.16, 1.16),
        yticks=[0, 25, 50, 75, 100],
        ylabel="Go choices (%)",
        xlabel="Actual machine order",
    )
    left.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)
    right.set(
        xticks=[0, 1],
        xticklabels=["B", "C"],
        ylim=(-3, 104),
        xlim=(-0.5, 1.5),
        yticks=[0, 50, 100],
        title="Individual Go (%)",
        xlabel="AV2 first",
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, "3b")
