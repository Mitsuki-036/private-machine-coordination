"""Figure 4c. Behavioural sources of capacity loss."""

import matplotlib.pyplot as plt
import pandas as pd
from figures.common import save
from simulation import TABLE


def main():
    s = pd.read_csv(TABLE)
    fig, (timeline, ax) = plt.subplots(2, 1, figsize=(4.0, 3.5), layout="constrained")
    timeline.barh([1, 0], [3.6, 1.2], left=[0, 6.4], height=0.38, color=["#A4C9BE", "#DF9464"])
    timeline.annotate("Idle", xy=(5, 0.45), ha="center")
    timeline.plot([3.6, 3.6, 6.4, 6.4], [0.85, 1.05, 1.05, 0.85], color=".35", lw=0.9)
    timeline.set(xticks=[0, 3.6, 6.4, 7.6], yticks=[0, 1], yticklabels=["Human", "AV2"], xlabel="Time (s)")
    d = s[s.analysis.eq("components")].sort_values("share_pct")
    ax.barh(d.label, d.share_pct, color=["#D9C8BC", "#D3A687", "#AB613C"])
    ax.set(xlabel="Share of recoverable capacity loss (%)", xlim=(0, 80))
    save(fig, "4c")
