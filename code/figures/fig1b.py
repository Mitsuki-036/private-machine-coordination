"""Figure 1b. Value of timely information."""

import matplotlib.pyplot as plt
import numpy as np
from model import SHORT, T, H, CUTOFF, machine_bounds
from figures.common import save


def main():
    fig, ax = plt.subplots(figsize=(3.7, 3.0), layout="constrained")
    ratio = np.linspace(max(H, CUTOFF) / T, 1, 121)
    informed, bound = machine_bounds(ratio * T)
    ax.plot(ratio, bound, "--", color=".32", label="Without private plan")
    ax.plot(ratio, informed, color="#23776c", label="Private plan (B, C)")
    ax.vlines(SHORT / T, 3, T, color="0.65", ls=":", lw=1)
    ax.plot([SHORT / T] * 2, machine_bounds(SHORT), "o", mfc="white", mec="#23776c")
    ax.set(xlim=(0.25, 1), ylim=(3, 3.8), xlabel="Short-state duration, $s/T$", ylabel="Machine delay (s)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "1b")
