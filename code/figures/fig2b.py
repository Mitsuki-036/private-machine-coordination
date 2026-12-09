"""Figure 2b. Delay by recipient."""

import matplotlib.pyplot as plt
import numpy as np

from preprocessing import load_trials
from figures.human import COLORS, MARKERS, estimates, interval
from figures.common import save


def main():
    trials = load_trials()
    stats = estimates()
    metrics = ["machine_delay_s", "human_delay_s", "group_delay_s"]
    # Individual dots use each participant's two state means. Group estimates pool trials within state.
    means = trials.groupby(["condition", "participant_id", "state"])[metrics].mean()
    people = 0.25 * means.xs("short", level="state") + 0.75 * means.xs("long", level="state")

    rng = np.random.default_rng(230)
    observations, upper = plt.subplots(1, 3, figsize=(8.7, 1.8), layout="constrained")
    for metric, title, ax in zip(metrics, ["Machines", "Human", "Group"], upper):
        for y, arm in zip([2, 1, 0], "ABC"):
            values = people.loc[arm, metric]
            ax.scatter(
                values,
                y + rng.uniform(-0.23, 0.23, len(values)),
                marker=MARKERS[arm],
                s=5,
                alpha=0.16,
                color=COLORS[arm],
                edgecolors="none",
            )
            interval(ax, y, stats.loc[(metric, arm)], COLORS[arm], MARKERS[arm])
        ax.set(
            title=title,
            xlim=(-0.4, 12.25),
            xticks=[0, 3, 6, 9, 12],
            ylim=(-0.52, 2.52),
            yticks=[2, 1, 0],
            yticklabels=list("ABC"),
        )
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    upper[1].set_xlabel("State-standardized delay (s/trial)")
    save(observations, "2b")
