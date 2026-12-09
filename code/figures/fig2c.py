"""Figure 2c. Protocol differences in delay."""

import matplotlib.pyplot as plt

from figures.human import estimates, interval
from figures.common import save


def main():
    stats = estimates()
    metrics = ["machine_delay_s", "human_delay_s", "group_delay_s"]
    contrasts, lower = plt.subplots(1, 3, figsize=(8.7, 1.65), layout="constrained")
    for metric, title, effect, bounds in zip(
        metrics, ["Machines", "Human", "Group"], lower, [(-3.5, 0.5), (-1, 5.2), (-1, 2.2)]
    ):
        effect.axvline(0, color=".6", ls="--", lw=0.7)
        for y, contrast in [(1, "B-A"), (0, "C-B")]:
            interval(effect, y, stats.loc[(metric, contrast)], "#4C5669", "o")
        effect.set(
            title=title, xlim=bounds, ylim=(-0.58, 1.58), yticks=[1, 0], yticklabels=["B − A", "C − B"]
        )
        effect.spines[["left", "top", "right"]].set_visible(False)
        effect.tick_params(axis="y", length=0)
    lower[1].set_xlabel("State-standardized difference (s/trial)")
    save(contrasts, "2c")
