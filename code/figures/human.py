"""Shared estimates, protocol symbols and intervals for the Study 2 panels."""

import pandas as pd

from figures.common import ROOT

COLORS = {"A": "#436779", "B": "#6C557C", "C": "#287D70"}
MARKERS = {"A": "o", "B": "s", "C": "D"}


def interval(ax, y, row, color, marker):
    ax.hlines(y, row.low, row.high, color=color, lw=1.3, zorder=3)
    ax.plot(row.estimate, y, marker, ms=4, mec=color, mfc="white", zorder=4)


def estimates():
    return pd.read_csv(ROOT / "results" / "tables" / "human.csv").set_index(["metric", "group"])
