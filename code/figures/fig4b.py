"""Figure 4b. Capacity loss across machine shares."""

import matplotlib.pyplot as plt
import pandas as pd
from figures.common import save
from simulation import TABLE


def main():
    s = pd.read_csv(TABLE)
    fig, ax = plt.subplots(figsize=(3.7, 3.0), layout="constrained")
    for model, color, marker, style in [("M0", "#71818C", "s", "--"), ("M2", "#277B70", "o", "-")]:
        d = s[s.analysis.eq("capacity") & s.model.eq(model)].sort_values("share_pct")
        ax.fill_between(d.share_pct, d.lo, d.hi, color=color, alpha=0.18)
        ax.errorbar(
            d.share_pct,
            d.value,
            yerr=[d.value - d.lo, d.hi - d.value],
            fmt=marker + style,
            color=color,
            mfc="white" if model == "M0" else color,
            ms=4,
            label=model,
        )
    ax.set(xlabel="Machine penetration (%)", ylabel="Capacity loss (%)", xticks=[10, 30, 50, 70, 90])
    ax.legend(frameon=False)
    save(fig, "4b")
