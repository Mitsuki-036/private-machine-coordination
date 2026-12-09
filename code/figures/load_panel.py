"""Shared demand-load axis and crossover inset for Figures 4e and 5c."""

import matplotlib.pyplot as plt
import numpy as np


def load_panel(series, capacity, root, ylabel, curves, limits, inset_limits):
    fig, ax = plt.subplots(figsize=(4.0, 3.2), layout="constrained")

    def forward(x):
        return np.where(x < 1, 1 + (x - 1) / 3, x)

    def inverse(x):
        return np.where(x < 1, 1 + 3 * (x - 1), x)

    ax.set_xscale("function", functions=(forward, inverse))
    ax.set(
        xlim=(0.4, 1.4),
        ylim=limits,
        xticks=[0.4, 0.7, 1, 1.2, 1.4],
        xlabel=r"Demand load, $\rho$",
        ylabel=ylabel,
    )
    ax.axhline(0, color=".4", ls="--", lw=0.7)
    ax.axvline(capacity, color=".4", ls="--", lw=0.7)
    inset = ax.inset_axes([0.14, 0.51, 0.45, 0.37])
    for metric, color, marker in curves:
        d = series.loc[series.metric.eq(metric) & series.load.between(0.4, 1.4)].sort_values("load")
        ax.fill_between(d.load, d.lo, d.hi, color=color, alpha=0.20)
        ax.plot(d.load, d.value, color=color, marker=marker, markevery=5, ms=3, label=metric.capitalize())
        if metric == "machine":
            zoom = d.loc[d.load.between(1.05, 1.15)]
            inset.fill_between(zoom.load, zoom.lo, zoom.hi, color=color, alpha=0.2)
            inset.plot(zoom.load, zoom.value, color=color, lw=1)
    inset.axhline(0, color=".4", ls="--", lw=0.6)
    inset.plot(root, 0, "o", color="#436B83", mfc="white", ms=3)
    inset.set(ylim=inset_limits, xlim=(1.05, 1.15), xticks=[1.05, 1.10, 1.15])
    inset.tick_params(labelsize=7)
    if len(curves) > 1:
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.20), ncol=2, frameon=False)
    return fig
