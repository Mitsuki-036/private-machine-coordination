"""Figure 5c. Load-dependent time savings."""

import pandas as pd
from figures.common import save
from figures.load_panel import load_panel
from simulation import TABLE


def main():
    s = pd.read_csv(TABLE)
    cap = s.query("analysis=='resource' and metric=='cap' and case=='R0'").value.item()
    root = s.query("analysis=='load_crossings' and block=='grid'").value.item()
    fig = load_panel(
        s.query("analysis=='load_response' and block=='grid'"),
        cap,
        root,
        "Time saved (s)",
        [("human", "#AB613C", "D"), ("machine", "#277B70", "o")],
        (-15, 250),
        (-0.8, 0.82),
    )
    save(fig, "5c")
