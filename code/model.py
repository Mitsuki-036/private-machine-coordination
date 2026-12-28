"""Study 1. Value of information and feasible delay pairs under immediate schedules."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

P, SHORT, LONG, T = 0.25, 2.7, 7.8, 3.6
H, REJOIN, RECOVER = 1.2, 3.0, 6.0
TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"


def bounds(short, p=P, cutoff=1.2, long=LONG):
    """Equation 3. Machine optimum, uninformed lower bound and switch probability."""
    u, v = T - short, min(long - T, 2 * cutoff)
    optimum = p * short + (1 - p) * T
    return optimum, optimum + np.minimum(p * u, (1 - p) * v), v / (u + v)


def delay(duration, order, action, recovery):
    """Machine and human entry delays in seconds under the earliest legal execution."""
    if order == "Y":
        return np.array([T, recovery if action == "Go" else T])
    wait = duration + T if REJOIN + H > duration else REJOIN
    return np.array([duration, 0 if action == "Go" else wait])


def frontier(points):
    """Vertices of the decreasing lower convex envelope in order of machine delay."""
    hull = []
    for x, y in sorted(set(points)):
        if hull and (x == hull[-1][0] or y >= hull[-1][1]):
            continue
        while len(hull) >= 2:
            (a, b), (c, d) = hull[-2:]
            if (c - a) * (y - d) > (d - b) * (x - c):
                break
            hull.pop()
        hull.append((x, y))
    return {point: rank for rank, point in enumerate(hull, 1)}


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    rows, theory = [], []
    for long, recovery in [(LONG, RECOVER), (4.5, RECOVER), (LONG, 4.4)]:
        optimum, bound, _ = bounds(SHORT, long=long)
        public = optimum + (1 - P) * T
        rules = list(product(("Go", "Wait"), "XY", "XY"))
        points = [
            tuple(P * delay(SHORT, x, a, recovery) + (1 - P) * delay(long, y, a, recovery))
            for a, x, y in rules
        ]
        ranks = frontier(points)
        for i, ((a, x, y), point) in enumerate(zip(rules, points), 1):
            rows.append((long, recovery, f"P{i}", a, x, y, *point, sum(point), ranks.get(point)))
        # Under B both possible actions share the same state-optimal machine orders.
        private = min(sum(pt) for (_, x, y), pt in zip(rules, points) if (x, y) == ("X", "Y"))
        theory.append(
            (
                long,
                recovery,
                optimum,
                bound,
                bound - optimum,
                SHORT + T,
                recovery - T,
                private,
                public,
                private - public,
            )
        )
    for name, values, columns in [
        (
            "theory",
            theory,
            "long_s recovery_s informed_s uninformed_bound_s saving_s missed_s blocked_s "
            "ideal_B_s ideal_C_s gain_s",
        ),
        (
            "frontier",
            rows,
            "long_s recovery_s rule action short_order long_order machine_s human_s group_s rank",
        ),
    ]:
        pd.DataFrame(values, columns=columns.split()).to_csv(
            TABLES / f"{name}.csv", index=False, float_format="%.10g"
        )

    # Section S3. Each pair of linear bounds meets at the reported critical probability.
    ratio = np.linspace(H / T, 1, 161)
    scan = pd.DataFrame({"s_over_T": ratio})
    for b in (0.3, 0.6, 1.2):
        optimum, lower, critical = bounds(ratio * T, cutoff=b)
        scan["informed_s"] = optimum
        scan[f"bound_b{b}_s"] = lower
        scan[f"critical_p_b{b}"] = critical
    scan.to_csv(TABLES / "bounds.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
