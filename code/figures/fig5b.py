"""Figure 5b. Long-state machine orders."""

import matplotlib.pyplot as plt
import pandas as pd
from figures.common import save
from simulation import TABLE


def main():
    s = pd.read_csv(TABLE)
    fig, ax = plt.subplots(figsize=(3.8, 2.6), layout="constrained")
    d = s.query("analysis=='orders'").set_index("case").loc[["B0", "C0", "B1", "C1"]]
    ax.barh(range(4), 100 * d.value, color="#277B70", height=0.55)
    ax.set(
        yticks=range(4),
        yticklabels=["Machine-only B₀", "Machine-only C₀", "Human-inclusive B₁", "Human-inclusive C₁"],
        xlim=(0, 100),
        xlabel="AV1 first in long state (%)",
    )
    ax.invert_yaxis()
    save(fig, "5b")
