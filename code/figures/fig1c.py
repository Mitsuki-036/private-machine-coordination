"""Figure 1c. Two coordination conflicts."""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from model import SHORT, LONG, T, H, REJOIN, RECOVER
from figures.common import save


def main():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharex=True, sharey=True, layout="constrained")
    for ax, title, entries, durations in zip(
        axes,
        ("Missed window (short, Wait)", "Blocked entry (long, Go)"),
        ((0, SHORT, SHORT + T), (T, 0, RECOVER)),
        ((SHORT, T, H), (LONG, T, H)),
    ):
        ax.barh([2, 1, 0], durations, left=entries, color=["#286859", "#91bca5", "#bc754f"], height=0.38)
        ax.set(title=title, xlabel="Time from release (s)", xlim=(-0.2, 12), ylim=(-0.6, 2.7))
    axes[0].set_yticks([2, 1, 0], ["AV1", "AV2", "Human"])
    axes[0].add_patch(Rectangle((0, -0.19), H, 0.38, fc="none", ec="#aa532b", ls="--"))
    axes[0].annotate("", (REJOIN, 0.15), (REJOIN, 0.85), arrowprops={"arrowstyle": "->"})
    axes[1].plot([0, RECOVER], [0, 0], color="#aa532b", ls="--", lw=1)
    axes[1].plot(0, 0, "x", color="#aa532b")
    save(fig, "1c")
