"""Read the released Study 2 tables and derive trial measures in seconds."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load_trials():
    people = pd.read_csv(DATA / "participants.csv")
    trials = pd.read_csv(DATA / "human_trials.csv")
    d = trials.merge(people, on="participant_id", validate="many_to_one")
    d = d.sort_values(["participant_id", "round"]).reset_index(drop=True)
    if len(d) != len(trials) or not d.groupby("participant_id").size().eq(20).all():
        raise ValueError("Expected 20 linked trials per participant.")
    if not np.array_equal(d["round"].to_numpy().reshape(-1, 20), np.tile(np.arange(1, 21), (len(people), 1))):
        raise ValueError("Expected a unique completed trial for every round.")
    if not (
        d.state.isin(["short", "long"]).all()
        and d.choice.isin(["Go", "Wait"]).all()
        and set(d.condition) == {"A", "B", "C"}
    ):
        raise ValueError("Unrecognized protocol, state or choice.")
    d["short"] = d.state.eq("short")
    d["go"] = d.choice.eq("Go")
    av1_first = np.where(d.condition.eq("A"), d.go, d.short)
    earliest = np.where(d.go, np.where(av1_first, 0.0, 6.0), np.where(av1_first, 6.3, 3.6))
    d["extra_delay_s"] = d.human_delay_s - earliest
    d["group_delay_s"] = d.human_delay_s + d.machine_delay_s
    if (d.extra_delay_s < -1e-7).any() or not d.input_lag_s.isna().eq(d.go & av1_first).all():
        raise ValueError("Execution outcomes violate the encounter rules.")
    return d
