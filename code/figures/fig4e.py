"""Figure 4e. Reversal in machine delays."""

import pandas as pd
from figures.common import save
from figures.load_panel import load_panel
from simulation import TABLE


def main():
    s = pd.read_csv(TABLE)
    cap = s.query("analysis=='resource' and case=='R0' and metric=='cap'").value.item()
    root = s.query("analysis=='crossings' and block=='grid'").value.item()
    fig = load_panel(
        s.query("analysis=='loads' and block=='grid'"),
        cap,
        root,
        "Extra machine delay (s)",
        [("machine", "#436B83", None)],
        (-5, 80),
        (-0.7, 1.35),
    )
    save(fig, "4e")
