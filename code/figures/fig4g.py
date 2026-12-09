"""Figure 4g. Waiting time of bypassing humans."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures.common import save
from simulation import TABLE


def main():
    s = pd.read_csv(TABLE)
    fig, ax = plt.subplots(figsize=(3.9, 2.7), layout="constrained")
    for k, color, shift, label in [
        (0, "#436B83", 0.11, r"$K=\infty$"),
        (20, "#AB613C", -0.11, r"$K=20$"),
    ]:
        d = s[s.analysis.eq("nonvisitors") & s.metric.eq("human_away") & s.K.eq(k)].sort_values("load")
        ax.errorbar(
            d.value,
            np.array([1, 0]) + shift,
            xerr=np.maximum(0, [d.value - d.lo, d.hi - d.value]),
            fmt="o",
            mfc=color if k else "white",
            color=color,
            label=label,
        )
    ax.axvline(0, color=".6", ls="--", lw=0.7)
    ax.set(
        ylim=(-0.4, 1.4),
        yticks=[1, 0],
        yticklabels=["1.39", "1.46"],
        ylabel=r"Demand load, $\rho$",
        xlabel="Extra human delay (s)",
    )
    ax.legend(frameon=False, ncol=2, fontsize=8)
    save(fig, "4g")
