"""Figure 1d. Machine and human delay."""

import matplotlib.pyplot as plt
import numpy as np
from model import expectation, frontier, ideal_public
from figures.common import save


def main():
    fig, ax = plt.subplots(figsize=(4.1, 3.25), layout="constrained")
    boundary = frontier()
    ax.plot(*boundary.T, "--", color=".32", label="Bound without public plan")
    b_wait = expectation("X", "Y", "Wait")
    b_go = expectation("X", "Y", "Go")
    b_mid = (b_wait + b_go) / 2
    c = ideal_public()
    ax.plot(*np.stack((b_wait, b_go)).T, "|-", color="#39786f", lw=1)
    for start, end in ((b_wait, boundary[1]), (b_wait, c)):
        ax.annotate("", end, start, arrowprops={"arrowstyle": "->", "color": ".35"})
    for point, label, marker, color in (
        (boundary[-1], "A (intent-responsive)", "o", "#467aa5"),
        (b_mid, "B (private plan)", "s", "#39786f"),
        (c, "C (public plan, ideal)", "D", "#ac7038"),
    ):
        ax.plot(*point, marker, mfc="white", mec=color, label=label, clip_on=False)
    ax.set(xlim=(3, 7), ylim=(0, 5), xlabel="Machine delay (s)", ylabel="Human delay (s)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    save(fig, "1d")
