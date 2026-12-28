"""Governance sensitivity to the human-delay weight and persistent A-like behaviour."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
# Four independent series of paired 4 × 8 networks, each with a 30% machine share.
# Columns give seed offset, batches per entrance and initial reservoir per entrance.
DESIGNS = {
    "weight_capacity": (75282830, 1536, 64),
    "weight_group_delay": (75402830, 1536, 0),
    "adaptation_capacity": (91402017, 6144, 64),
    "adaptation_machine_delay": (91382017, 1536, 0),
}


@lru_cache(None)
def mixed_bank():
    from behavior import latent_profiles, observed, profiles

    a = profiles("A").copy()
    b = profiles("B")
    pooled_b = latent_profiles(observed()["B"], "B")[1][0]
    # Go-Y and Wait-X never occurred in A. Transfer their pooled B latencies.
    a[:, 2:66] = pooled_b[2:66]
    a[:, 130:194] = pooled_b[130:194]
    return np.vstack([b, a]), len(b), len(a)


def replay(row):
    from network import capacity, crossed, generate_network, inputs, reference_work

    seed, batches, reservoir = DESIGNS[row.design]
    w = generate_network(seed + row.rep, 4, 8, row.load, 0.3, batches=batches)
    policy = inputs(w, row.arm + ("1" if row.alpha else ""))._replace(alpha=row.alpha)
    if row.a_fraction:
        bank, n_b, n_a = mixed_bank()
        a_type = w.uniforms[0, :, 2] < row.a_fraction
        donor = np.where(
            a_type, n_b + (w.donor[:, 0] * n_a).astype(int), (w.donor[:, 1] * n_b).astype(int)
        ).astype(np.int32)
        # The policy keeps its original B forecast when the actual people change.
        policy = policy._replace(bank=bank, donor=donor)
    trace = crossed(w, policy, reservoir)
    if reservoir:
        return capacity(trace, w, reference_work(0.3))
    delay = trace.delay()
    return delay[w.role != 2].mean() if row.design == "adaptation_machine_delay" else delay.mean()


def summarize(raw):
    rows = []
    for key, group in raw.groupby(["design", "load", "arm", "a_fraction"]):
        design, load, arm, fraction = key
        values = group.pivot(index="rep", columns="alpha", values="outcome")
        if values.isna().any().any():
            raise ValueError("Incomplete paired sensitivity grid")
        for alpha, series in values.items():
            row = dict(
                design=design,
                load=load,
                arm=arm,
                a_fraction=fraction,
                alpha=alpha,
                estimate=series.mean(),
                n=len(series),
            )
            if design == "weight_capacity" and arm == "B":
                # Seven-weight family used for the reported private-scheduler capacity curve.
                error = t.ppf(1 - 0.025 / len(values.columns), len(series) - 1) * series.sem()
                row.update(low=series.mean() - error, high=series.mean() + error)
            rows.append(row)
        if design.startswith("adaptation"):
            delta = values[1] - values[0]
            # Simultaneous 95% intervals over B-like, mixed and A-like populations.
            half = t.ppf(1 - 0.05 / (2 * 3), len(delta) - 1) * delta.sem()
            rows.append(
                dict(
                    design=design,
                    load=load,
                    arm=arm,
                    a_fraction=fraction,
                    alpha=1,
                    reference_alpha=0,
                    estimate=delta.mean(),
                    n=len(delta),
                    low=delta.mean() - half,
                    high=delta.mean() + half,
                )
            )
        else:
            delta = values[2] - values[1]
            rows.append(
                dict(
                    design=design,
                    load=load,
                    arm=arm,
                    a_fraction=fraction,
                    alpha=2,
                    reference_alpha=1,
                    estimate=delta.mean(),
                    n=len(delta),
                )
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", choices=["all", *DESIGNS], help="Regenerate archived network outcomes."
    )
    parser.add_argument("--rep", type=int, help="Limit replay to this paired replicate.")
    args = parser.parse_args()
    raw = pd.read_csv(ROOT / "data" / "sensitivity.csv", float_precision="round_trip")
    if args.replay:
        selected = raw if args.replay == "all" else raw[raw.design.eq(args.replay)]
        if args.rep is not None:
            selected = selected[selected.rep.eq(args.rep)]
        if selected.empty:
            parser.error("The selected replicate does not occur in this design.")
        for row in selected.itertuples():
            np.testing.assert_allclose(replay(row), row.outcome, rtol=1e-8, atol=1e-7)
        print(f"Re-simulated {len(selected)} sensitivity outcomes.")
    else:
        out = ROOT / "results" / "tables" / "sensitivity.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        summarize(raw).to_csv(out, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
