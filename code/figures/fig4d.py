"""Figure 4d. Predicted and observed loss peaks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures.common import save
from simulation import TABLE


def main():
    s = pd.read_csv(TABLE)
    fig, ax = plt.subplots(figsize=(3.5, 3.5), layout="constrained")
    d = s[s.analysis.eq("peaks") & s.scenario.gt(0)]
    ax.plot([9, 60], [9, 60], "--", lw=0.8, color=".5")
    ax.errorbar(
        100 * d.balance,
        100 * d.value,
        yerr=100 * np.maximum(0, [d.value - d.lo, d.hi - d.value]),
        fmt="o",
        mfc="white",
        color="#436B83",
        ms=4,
    )
    mae = s.loc[s.analysis.eq("peak_accuracy"), "value"].item() * 100
    ax.text(0.95, 0.07, f"MAE {mae:.2f} pp", ha="right", transform=ax.transAxes)
    ax.set(
        xlim=(9, 60),
        ylim=(9, 60),
        aspect="equal",
        xlabel="Predicted peak (%)",
        ylabel="Observed peak (%)",
    )
    save(fig, "4d")
