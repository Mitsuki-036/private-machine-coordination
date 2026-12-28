"""Summarize the paired network experiments or regenerate their event histories."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "simulation_results.csv"
TABLE = ROOT / "results" / "tables" / "simulation.csv"
SEED = 7305621


def paired_band(matrix):
    """Simultaneous 95% multiplier band over columns; resample whole paired worlds."""
    a = np.asarray(matrix)
    n = len(a)
    mean, sd = a.mean(0), a.std(0, ddof=1)
    active = sd > 1e-11
    critical = t.ppf(0.975, n - 1)
    if active.any():
        weights = np.random.default_rng(SEED + 17000).standard_normal((5999, n))
        scores = (a[:, active] - mean[active]) / (sd[active] * np.sqrt(n - 1))
        critical = max(critical, np.quantile(np.abs(weights @ scores).max(1), 0.95))
    error = critical * sd / np.sqrt(n)
    return np.stack([mean, mean - error, mean + error], axis=-1)


def fieller(x, y):
    x, y = np.asarray(x), np.asarray(y)
    a, b = x.mean(), y.mean()
    cov = t.ppf(0.975, len(x) - 1) ** 2 * np.cov(x, y) / len(x)
    quadratic = [b * b - cov[1, 1], -2 * (a * b - cov[0, 1]), a * a - cov[0, 0]]
    if quadratic[0] <= 0 or np.polyval(quadratic, a / b) > 1e-10:
        raise ValueError("Unbounded Fieller interval")
    return np.r_[a / b, np.sort(np.roots(quadratic))]


def crossing(levels, delta):
    hits = np.flatnonzero((delta[:-1] < 0) & (delta[1:] >= 0))
    if len(hits) != 1:
        return np.nan
    i = hits[0]
    return levels[i] - delta[i] * (levels[i + 1] - levels[i]) / (delta[i + 1] - delta[i])


def summarize(raw):
    rows = []

    def save(analysis, interval, **keys):
        value, lo, hi = interval
        rows.append(dict(analysis=analysis, **keys, value=value, lo=lo, hi=hi))

    def sample(name):
        return raw.loc[raw.experiment == name]

    def point(analysis, value, **keys):
        save(analysis, (value, np.nan, np.nan), **keys)

    for (model, p), cell in sample("capacity").groupby(["model", "share"]):
        capacity = cell.pivot(index="rep", columns="case", values="cap")
        ratio = fieller(capacity.B, capacity.A)
        save(
            "capacity",
            100 * (1 - ratio[[0, 2, 1]]),
            model=model,
            share_pct=100 * p,
            n_pairs=len(capacity),
        )

    repairs = sample("repairs").pivot(index="rep", columns="case", values="cap")
    labels = ("Short-state Wait", "Long-state Go", "Extra execution delay")
    effects = []
    for bit in (1, 2, 4):
        marginal = sum(
            (1 / 6 if mask.bit_count() == 1 else 1 / 3)
            * (repairs[f"R{mask | bit}"] - repairs[f"R{mask}"])
            for mask in range(8)
            if not mask & bit
        )
        effects.append(marginal)
    total = (repairs.R7 - repairs.R0).mean()
    for label, bounds in zip(labels, paired_band(np.column_stack(effects))):
        save("components", bounds, label=label, share_pct=100 * bounds[0] / total, n_pairs=len(repairs))
    base = sample("repairs").groupby("case")[["idle", "idle_q", "cap"]].mean()
    for case in ("R0", "B1"):
        for k in base:
            point("resource", base.loc[case, k], case=case, metric=k)
    idle_reduction = base.at["R0", "idle"] - base.at["B1", "idle"]
    reference = 0.15 * (0.25 * 2.7 + 0.75 * 7.8 + 3.6) + 0.70 * 1.2
    point("capacity_gain", idle_reduction * reference / (0.15 * 3.6 + 0.70 * 1.2), metric="predicted")
    family = repairs[["B1", "A", "F", "FyB", "R1", "R2", "R4", "R7"]].sub(repairs.R0, axis=0)
    save("capacity_gain", paired_band(family)[0], metric="observed")

    rng = np.random.default_rng(SEED + 15000)
    n = 24
    counts = rng.multinomial(n, np.full(n, 1 / n), 4000)
    multipliers = rng.standard_normal((5999, n))
    errors = []
    for scenario, cell in sample("workload").groupby("scenario"):
        cube = cell.pivot(index="rep", columns=["case", "share"], values="cap")
        p = cube.B0.columns.to_numpy()
        baseline = cube.B0.to_numpy()
        mb = baseline.mean(0)
        scores = []
        for case in ("B1", "A", "F"):
            comp = cube[case].to_numpy()
            mc = comp.mean(0)
            influence = -(baseline - mb) / mc + mb * (comp - mc) / mc**2
            sd = influence.std(0, ddof=1)
            active = sd > 1e-12
            scores.append(influence[:, active] / (sd[active] * np.sqrt(n - 1)))
            if case == "A":
                loss = 1 - mb / mc
                index = loss.argmax()
                peak = p[index]
                peak_se = sd[index] / np.sqrt(n)
                boot = p[np.argmax(1 - (counts @ baseline) / (counts @ comp), axis=1)]
        critical = max(
            t.ppf(0.975, n - 1), np.quantile(np.abs(multipliers @ np.column_stack(scores)).max(1), 0.95)
        )
        h, r, long = cell.iloc[0][["h", "r", "long"]]
        prediction = h / (h + r * (0.25 * 2.7 + 0.75 * long))
        save(
            "peaks",
            [peak, *np.quantile(boot, [0.025, 0.975])],
            scenario=scenario,
            h=h,
            r=r,
            long=long,
            balance=prediction,
            n_pairs=n,
        )
        if scenario == 0:
            save(
                "peak_loss",
                100
                * np.array(
                    [loss[index], loss[index] - critical * peak_se, loss[index] + critical * peak_se]
                ),
                share_pct=100 * peak,
            )
        else:
            errors.append(np.r_[abs(peak - prediction), abs(boot - prediction)])
    mean_error = np.mean(errors, axis=0)
    save("peak_accuracy", [mean_error[0], *np.quantile(mean_error[1:], [0.025, 0.975])])

    for block, cell in sample("demand").groupby("block"):
        for name, other in [("loads", "A"), ("load_response", "B1")]:
            for metrics in [["human", "machine"], ["m_local", "m_queue"]]:
                delta = []
                for metric in metrics:
                    curve = cell.pivot(index="rep", columns=["case", "load"], values=metric)
                    levels = curve.B0.columns.to_numpy()
                    delta.append((curve.B0 - curve[other]).to_numpy())
                intervals = paired_band(np.column_stack(delta)).reshape(2, len(levels), 3)
                for metric, summary in zip(metrics, intervals):
                    for level, bounds in zip(levels, summary):
                        if metric in ("m_local", "m_queue") and (block != "grid" or level != 1.3944):
                            continue
                        save(name, bounds, block=block, metric=metric, load=level, n_pairs=len(curve))
                if metrics[1] == "machine":
                    root = crossing(levels, delta[1].mean(0))
                    if name == "loads":
                        point("crossings", root, block=block)
                    else:
                        n = len(delta[1])
                        weights = np.random.default_rng(SEED + 11111).multinomial(
                            n, np.full(n, 1 / n), 3000
                        )
                        roots = [crossing(levels, d) for d in weights @ delta[1] / n]
                        save(
                            "load_crossings",
                            [root, *np.nanquantile(roots, [0.025, 0.975])],
                            block=block,
                            human_saved=np.interp(root, levels, delta[0].mean(0)),
                        )

    # The archived all-agent delay bands use the original third outcome family:
    # group delay, human local coordination delay and remaining human queue delay.
    grid = sample("demand").query("block=='grid' and case in ['B0', 'B1']").copy()
    grid["h_queue"] = grid.human - grid.h_local
    metrics = ["group", "h_local", "h_queue"]
    curve = grid.pivot(index="rep", columns=["case", "load"], values=metrics)
    delta = curve.xs("B0", axis=1, level="case") - curve.xs("B1", axis=1, level="case")
    band = paired_band(delta)
    for (metric, load), bounds in zip(delta.columns, band):
        if metric == "group":
            save("load_response", bounds, block="grid", metric=metric, load=load, n_pairs=len(delta))

    for K, cell in sample("terminal").groupby("K"):
        cols = ["nonvisitor", "human_away", "machine_away"]
        wide = cell.pivot(index="rep", columns=["case", "load"], values=cols)
        diff = wide.xs("terminal_B", axis=1, level="case") - wide.xs("all_A", axis=1, level="case")
        for (metric, load), bounds in zip(diff.columns, paired_band(diff)):
            save("nonvisitors", bounds, K=K, load=load, metric=metric, n_pairs=len(diff))
    for (stage, src, dst), cell in sample("edge").groupby(["stage", "from_lane", "to_lane"]):
        point("edges", cell.extra_pp.mean(), stage=stage, from_lane=src, to_lane=dst)
    for (L, W), cell in sample("size").groupby(["L", "W"]):
        waits = cell.pivot(index="rep", columns=["model", "case"], values="group")
        gain, ideal = waits.M2.B - waits.M2.C, waits.M0.B - waits.M0.C
        save(
            "retention",
            100 * fieller(gain, ideal),
            nodes=L * W,
            n_pairs=len(waits),
            empirical_gain_s=gain.mean(),
            ideal_gain_s=ideal.mean(),
        )
    for case, cell in sample("order").groupby("case"):
        point("orders", cell.long_xrate.mean(), case=case)
    point("orders", 0.0, case="C0")  # Under alpha=0 a long state always puts AV2 first.
    for metric in ("human", "machine", "group"):
        waits = sample("savings").pivot(index="rep", columns="case", values=metric)
        for case in ("C0", "B1", "C1"):
            delta = waits.B0 - waits[case]
            error = t.ppf(1 - 0.025 / 12, len(delta) - 1) * delta.sem()
            save(
                "savings",
                [delta.mean(), delta.mean() - error, delta.mean() + error],
                case=case,
                metric=metric,
                n_pairs=len(delta),
            )
    for (K, load, case), cell in sample("backlog").groupby(["K", "load", "case"]):
        point("backlog", 100 * cell.growth.mean(), K=K, load=load, case=case, n_pairs=len(cell))
    result = pd.DataFrame(rows)
    methods = {
        "capacity": "paired Fieller",
        "retention": "paired Fieller",
        "components": "paired Gaussian multiplier",
        "capacity_gain": "paired Gaussian multiplier",
        "peak_loss": "paired Gaussian multiplier",
        "peaks": "paired network bootstrap",
        "peak_accuracy": "paired network bootstrap",
        "load_crossings": "paired network bootstrap",
        "loads": "paired Gaussian multiplier",
        "load_response": "paired Gaussian multiplier",
        "nonvisitors": "paired Gaussian multiplier",
        "savings": "Bonferroni paired t (12 comparisons)",
    }
    result["interval_method"] = result.analysis.map(methods).where(result.lo.notna())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", help="Experiment name, or all. Re-simulates and checks archived values."
    )
    parser.add_argument("--rep", type=int, help="Limit replay to this zero-based replicate.")
    parser.add_argument("--limit", type=int, help="Limit replay to this many design rows.")
    args = parser.parse_args()
    raw = pd.read_csv(DATA, low_memory=False, float_precision="round_trip")
    if args.replay:
        from network import regenerate

        selected = raw if args.replay == "all" else raw[raw.experiment == args.replay]
        if args.rep is not None:
            selected = selected[selected.rep == args.rep]
        if args.limit is not None:
            selected = selected.head(args.limit)
        if selected.empty:
            parser.error("No design rows match the selection")
        for row in selected.itertuples():
            for key, value in regenerate(row).items():
                np.testing.assert_allclose(
                    value,
                    getattr(row, key),
                    atol=1e-7,
                    rtol=1e-8,
                    err_msg=f"{row.experiment}, rep={row.rep}, {key}",
                )
        print(f"Re-simulated and matched {len(selected)} design rows.")
    else:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        summarize(raw).to_csv(TABLE, index=False)


if __name__ == "__main__":
    main()
