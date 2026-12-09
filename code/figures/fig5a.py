"""Figure 5a. Transparency gains across network sizes."""

import matplotlib.pyplot as plt
import pandas as pd
from figures.common import save
from simulation import TABLE


def main():
    s = pd.read_csv(TABLE)
    d = s.loc[s.analysis.eq("retention")].sort_values("nodes")
    human = pd.read_csv(TABLE.with_name("human.csv")).query("metric=='gain_pct' and group=='B-C'").iloc[0]
    fig, ax = plt.subplots(figsize=(4.0, 3.1), layout="constrained")
    ax.errorbar(
        d.nodes,
        d.value,
        yerr=[d.value - d.lo, d.hi - d.value],
        fmt="o-",
        ms=4,
        color="#277B70",
        label="Network",
    )
    ax.errorbar(
        1,
        human.estimate,
        yerr=[[human.estimate - human.low], [human.high - human.estimate]],
        fmt="D",
        mfc="white",
        ms=5,
        color="#AB613C",
        label="Study 2",
    )
    ax.set(xscale="log", ylim=(0, 40), xlabel="System size (nodes)", ylabel="Ideal gain realized (%)")
    ax.legend(frameon=False, ncol=2)
    save(fig, "5a")
