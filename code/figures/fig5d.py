"""Figure 5d. Paired benefits across governance policies."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures.common import save
from simulation import DATA, TABLE


def main():
    s = pd.read_csv(TABLE)
    raw = pd.read_csv(DATA, usecols=["experiment", "case", "rep", "human", "machine", "group"])
    paired = raw.loc[raw.experiment.eq("savings")]
    offsets = np.random.default_rng(89419).permutation(np.linspace(-0.15, 0.15, paired.rep.nunique()))
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.35), sharey=True, layout="constrained")
    for ax, metric, color in zip(axes, ["human", "machine", "group"], ["#AB613C", "#277B70", "#4C5669"]):
        means = s.loc[s.analysis.eq("savings") & s.metric.eq(metric)].set_index("case")
        obs = paired.pivot(index="rep", columns="case", values=metric).sort_index()
        for y, case in enumerate(["C1", "B1", "C0"]):
            effect = obs.B0 - obs[case]
            ax.scatter(effect, y + offsets, s=8, c=color, alpha=0.18, lw=0)
            r = means.loc[case]
            ax.errorbar(r.value, y, xerr=[[r.value - r.lo], [r.hi - r.value]], fmt="o", color=color, ms=5)
        ax.axvline(0, color=".6", ls="--", lw=0.7)
        ax.set(yticks=[0, 1, 2], yticklabels=["C₁", "B₁", "C₀"], title=metric.capitalize())
    fig.supxlabel("Time saved (s)")
    save(fig, "5d")
