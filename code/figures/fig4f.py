"""Figure 4f. Spillovers along the network."""

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from figures.common import save
from simulation import TABLE


def main():
    s = pd.read_csv(TABLE)
    fig, ax = plt.subplots(figsize=(4.1, 3.0), layout="constrained")
    levels = {lane: 7 - i for i, lane in enumerate([0, 1, 7, 2, 6, 3, 5, 4])}
    base = np.array(to_rgb("#83939F"))
    for edge in s[s.analysis.eq("edges")].sort_values("value").itertuples():
        end = np.array(to_rgb("#C35C3E" if edge.value > 0 else "#4987A0"))
        strength = min(abs(edge.value) / 4.24, 1)
        ax.plot(
            [edge.stage, edge.stage + 1],
            [levels[edge.from_lane], levels[edge.to_lane]],
            color=base + (end - base) * strength**0.58,
            lw=0.45 + 1.25 * strength,
        )
    # Observed bypass path in the first realization of the high-load intervention.
    path = [levels[i] for i in [3, 2, 1, 2]]
    ax.plot(range(1, 5), path, color="white", lw=4)
    ax.plot(range(1, 5), path, color="#277B70", lw=2)
    for stage in range(1, 5):
        colors = ["#EC967A" if stage == 4 and lane == 0 else "#AEC8D7" for lane in levels]
        ax.scatter([stage] * 8, list(levels.values()), c=colors, s=32, edgecolors=".2", zorder=3, lw=0.7)
    ax.set(xticks=range(1, 5), xticklabels=[f"Stage {i}" for i in range(1, 5)], yticks=[])
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color="#AEC8D7", label="A"),
            Line2D([], [], marker="o", ls="", color="#EC967A", label="B"),
            Line2D([], [], color="#277B70", label="Bystander"),
            Line2D([], [], color="#C35C3E", label="Increased holding"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=2,
        fontsize=8,
        frameon=False,
    )
    save(fig, "4f")
