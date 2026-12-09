"""Study 1. Earliest legal entry under immediate schedules (seconds)."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


P, SHORT, LONG, T = 0.25, 2.7, 7.8, 3.6
H, CUTOFF, REJOIN, RECOVER = 1.2, 1.2, 3.0, 6.0
TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"


def machine_bounds(short):
    """Equation 1. Return the optimal informed delay and the uninformed bound."""
    informed = P * short + (1 - P) * T
    cutoff = np.minimum(CUTOFF, short)
    loss = np.minimum(P * (T - short), (1 - P) * np.minimum(LONG - T, 2 * cutoff))
    return informed, informed + loss


def delay(duration, order, action):
    """Combined machine delay and human delay at the earliest legal execution."""
    if order == "X":
        human = 0 if action == "Go" else (duration + T if REJOIN + H > duration else REJOIN)
        return np.array([duration, human])
    # T is the lower bound on recovery in the off-policy short-state Y/Go cell.
    human = RECOVER if action == "Go" and duration == LONG else T
    return np.array([T, human])


def expectation(short_order, long_order, action):
    return P * delay(SHORT, short_order, action) + (1 - P) * delay(LONG, long_order, action)


def frontier():
    """Lower convex envelope of deterministic rules with uninformed human choice."""
    rules = [expectation(x, y, a) for x, y, a in product("XY", "XY", ("Go", "Wait"))]
    hull = []
    for point in sorted(set(map(tuple, rules))):
        if hull and (point[0] == hull[-1][0] or point[1] >= hull[-1][1]):
            continue
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (b[0] - a[0]) * (point[1] - b[1]) > (b[1] - a[1]) * (point[0] - b[0]):
                break
            hull.pop()
        hull.append(point)
    return np.array(hull)


def ideal_public():
    return P * delay(SHORT, "X", "Go") + (1 - P) * delay(LONG, "Y", "Wait")


def main():
    private = expectation("X", "Y", "Wait")
    public = ideal_public()
    informed, bound = machine_bounds(SHORT)
    values = {
        "informed_machine_delay": informed,
        "uninformed_machine_bound": bound,
        "machine_saving": bound - informed,
        "best_uninformed_group_delay": private.sum(),
        "ideal_public_group_delay": public.sum(),
        "ideal_transparency_gain": private.sum() - public.sum(),
    }
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.Series(values, name="seconds_per_trial").rename_axis("quantity").to_csv(TABLES / "theory.csv")


if __name__ == "__main__":
    main()
