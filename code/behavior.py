"""Fit Study 3 profiles and validate their choice probabilities and single-node delays."""

from functools import lru_cache
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, expit, logit

from preprocessing import load_trials

ROOT = Path(__file__).resolve().parents[1]
Q = 64
SEED = 36902841
SECONDS = 6.0  # One simulation time unit.


class Trials(NamedTuple):
    short: np.ndarray
    go: np.ndarray
    order_x: np.ndarray
    lag: np.ndarray
    human: np.ndarray
    machine: np.ndarray


@lru_cache(None)
def observed():
    data = load_trials().sort_values(["condition", "participant_id", "round"])
    arms = {}
    for arm, frame in data.groupby("condition"):

        def matrix(column):
            return frame[column].to_numpy().reshape(-1, 20)

        if not (matrix("round") == np.arange(1, 21)).all():
            raise ValueError("Profiles require 20 ordered rounds per participant.")
        short, go = matrix("short"), matrix("go")
        order_x = go if arm == "A" else short
        lag = matrix("input_lag_s") / SECONDS
        if not np.array_equal(np.isfinite(lag), ~(go & order_x)):
            raise ValueError("Missing input latency on a manual action.")
        arms[arm] = Trials(
            short, go, order_x, lag, matrix("human_delay_s") / SECONDS, matrix("machine_delay_s") / SECONDS
        )
    return arms


def subset(trials, rows):
    return Trials(*(column[rows] for column in trials))


def local_times(short, go, order_x, lag):
    """Human entry delay and combined machine delay in simulation units."""
    duration = np.where(short, 0.45, 1.3)
    wait_floor = np.where(order_x, duration + 0.6, 0.6)
    human = np.where(go, np.where(order_x, 0.0, 1.0 + lag), np.maximum(0.5 + lag, wait_floor))
    return human, np.where(order_x, duration, 0.6)


def beta_prior(successes, totals):
    """Fit beta-binomial hyperparameters by marginal maximum likelihood."""

    def objective(theta):
        a, b = np.exp(theta)
        return -np.sum(betaln(a + successes, b + totals - successes) - betaln(a, b))

    fit = minimize(objective, [1.0, 0.0], method="L-BFGS-B", bounds=[(-8, 9)] * 2)
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.exp(fit.x)


def latent_profiles(t, arm, *, fit_rows=None):
    """Columns: two Go probabilities, then Wait-X, Wait-Y and Go-Y latency quantiles."""
    people = np.zeros((len(t.go), 2 + 3 * Q))
    pooled = np.zeros((1, 2 + 3 * Q))
    # A and B cannot condition the choice on the private state. In C, X is
    # disclosed in short states and Y in long states.
    cells = [(arm, np.ones_like(t.go))] if arm != "C" else [("C-X", t.short), ("C-Y", ~t.short)]
    for column, (name, mask) in enumerate(cells):
        totals, successes = mask.sum(axis=1), (mask & t.go).sum(axis=1)
        a, b = beta_prior(successes, totals)
        people[:, column] = (successes + a) / (totals + a + b)
        pooled[:, column] = successes.sum() / totals.sum()
        if fit_rows is not None:
            fit_rows.extend([("prior_kappa", "M2", name, a + b), ("prior_mean", "M2", name, a / (a + b))])
    if arm != "C":
        people[:, 1] = people[:, 0]
        pooled[:, 1] = pooled[:, 0]

    quantiles = (np.arange(Q) + 0.5) / Q
    for j, mask in enumerate([~t.go & t.order_x, ~t.go & ~t.order_x, t.go & ~t.order_x]):
        support = np.sort(t.lag[mask])
        if not len(support):  # A never has Wait-X or Go-Y.
            continue
        columns = slice(2 + j * Q, 2 + (j + 1) * Q)
        population_cdf = (np.arange(len(support)) + 1) / len(support)
        pooled[0, columns] = support[np.searchsorted(population_cdf, quantiles)]
        for i in range(len(people)):
            personal = np.sort(t.lag[i, mask[i]])
            cdf = (4 * population_cdf + np.searchsorted(personal, support, side="right")) / (
                4 + len(personal)
            )
            people[i, columns] = support[np.searchsorted(cdf, quantiles)]
    return people, pooled


@lru_cache(None)
def profiles(arm):
    """Full-sample M2 profiles in stable participant order for paired network runs."""
    return latent_profiles(observed()[arm], arm)[0]


def history(round_no, previous_go, previous_delay, changed):
    first = round_no == 1
    return np.stack(
        np.broadcast_arrays(
            1.0,
            (round_no - 10.5) / 10,
            np.where(first, 0.0, previous_go - 0.5),
            np.where(first, 0.0, np.minimum(previous_delay, 2.0) - 0.7),
            np.where(first, 0.0, changed),
            first,
        ),
        axis=-1,
    )


def trial_history(t, arm):
    previous_state = np.roll(t.short, 1, axis=1)
    return history(
        np.arange(1, 21),
        np.roll(t.go, 1, axis=1),
        np.roll(t.human, 1, axis=1),
        (t.short != previous_state) & (arm == "C"),
    )


def dynamic_coefficients(t, arm, bank):
    """Ridge logistic history adjustment to M2 choice offsets (supplementary M3)."""
    x = trial_history(t, arm).reshape(-1, 6)
    y = t.go.ravel().astype(float)
    offset = logit(np.where(t.short, bank[:, 0, None], bank[:, 1, None])).ravel()

    def objective(beta):
        eta = offset + np.einsum("ij,j->i", x, beta)
        cost = np.logaddexp(0.0, eta).sum() - y @ eta + 0.5 * (beta @ beta)
        gradient = np.einsum("i,ij->j", expit(eta) - y, x) + beta
        return cost, gradient

    fit = minimize(objective, np.zeros(6), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def heldout_scores(t, arm, bank, beta=None):
    """Update the mixture over training profiles after scoring each held-out choice."""
    weights = np.full((len(t.go), len(bank)), 1 / len(bank))
    x = trial_history(t, arm)
    predictions = np.empty(t.go.shape)
    for k in range(20):
        base = bank[:, (~t.short[:, k]).astype(int)].T
        prob = base if beta is None else expit(logit(base) + (x[:, k] @ beta)[:, None])
        predictions[:, k] = (weights * prob).sum(axis=1)
        weights *= np.where(t.go[:, k, None], prob, 1 - prob)
        weights /= weights.sum(axis=1, keepdims=True)
    loss = -np.where(t.go, np.log(predictions), np.log1p(-predictions)).mean(axis=1)
    brier = ((t.go - predictions) ** 2).mean(axis=1)
    return loss, brier


def single_node(arm, bank, model, beta=None):
    """Generate 40,000 persistent profiles over 20 rounds. Report standardized seconds."""
    short = np.random.default_rng(SEED + 3).random((40_000, 20)) < 0.25
    rng = np.random.default_rng(SEED + 4)
    n = len(short)
    slot = rng.integers(len(bank), size=n)
    previous_go = previous_delay = np.zeros(n)
    group = np.empty(short.shape)
    for k in range(20):
        state = short[:, k]
        prob = bank[slot, (~state).astype(int)]
        if beta is not None:
            x = history(k + 1, previous_go, previous_delay, (short[:, k - 1] != state) & (arm == "C"))
            prob = expit(logit(prob) + np.einsum("ij,j->i", x, beta))
        if model == "M0":
            go = state if arm == "C" else np.full(n, arm == "A")
            lag = 0.0
        else:
            go = rng.random(n) < prob
            order_x = go if arm == "A" else state
            action = np.where(go, 2, np.where(order_x, 0, 1))
            lag = bank[slot, 2 + Q * action + rng.integers(Q, size=n)]
        order_x = go if arm == "A" else state
        human, machine = local_times(state, go, order_x, lag)
        previous_go, previous_delay = go, human
        group[:, k] = (human + machine) * SECONDS
    return 0.25 * group[short].mean() + 0.75 * group[~short].mean()


def replay(t, arm):
    """Run one isolated three-vehicle encounter per trial through the event engine."""
    from network import crossed, generate_network, inputs

    n = t.go.size
    w = generate_network(111, 1, n, 0.85, 2 / 3, batches=1)
    w = replace(
        w,
        role=np.tile(np.arange(3, dtype=np.int8), n),
        source=np.zeros(3 * n),
        short=np.repeat(t.short.ravel(), 3)[None, :],
    )
    # Each trial supplies its recorded choice and action latency to the same
    # engine that schedules queues; probability and quantile draws are fixed.
    bank = np.zeros((n, 2 + 3 * Q))
    bank[:, :2] = t.go.reshape(-1, 1)
    bank[:, 2:] = np.nan_to_num(t.lag.reshape(-1, 1))
    params = inputs(w, arm)._replace(bank=bank, donor=np.repeat(np.arange(n, dtype=np.int32), 3))
    trace = crossed(w, params)
    entry = trace.entries[0].reshape(n, 3)
    machine_x = np.isclose(t.machine, np.where(t.short, 0.45, 1.3))
    if not np.array_equal(trace.plans[0, 2::3] % 2, machine_x.ravel()):
        raise ValueError(f"Machine order differs from recorded machine delay in {arm}.")
    error = max(
        np.abs(entry[:, 2] - t.human.ravel() * SECONDS).max(),
        np.abs(entry[:, :2].sum(axis=1) - t.machine.ravel() * SECONDS).max(),
    )
    if error > 1e-8:
        raise ValueError(f"Event replay differs from recorded entry delays in {arm}.")
    return error


# Design settings for the participant-refit contrasts reported in Supplementary Section S9.
class RefitDesign(NamedTuple):
    name: str
    stages: int
    width: int
    share: float
    batches: int
    seed: int
    pairs: int
    loads: tuple
    contrast: str
    metrics: tuple


REFIT_DESIGNS = (
    RefitDesign("disclosure_64", 4, 16, 2/3, 48, 75322830, 20, (1.1,), "C-B", ("group",)),
    RefitDesign("disclosure_1024", 8, 128, 2/3, 24, 75322830, 20, (1.1,), "C-B", ("group",)),
    RefitDesign("critical", 4, 8, .30, 768, 75522830, 12, (1.3943830711573746,), "B1-B0", ("human", "machine")),
    RefitDesign("governance", 4, 8, .30, 768, 91412017, 6, (1.3944,), "C1-B1", ("group",)),
    RefitDesign("load_scan", 4, 8, .30, 1536, 7308621, 3, (.60, 1.25), "B1-B0", ("machine",)),
)


def refit_contrast(design, load, draw, banks):
    """Average the paired delay difference over networks within this participant refit."""
    from network import crossed, generate_network, inputs

    alt, base = design.contrast.split("-")
    paired = []
    for rep in range(design.pairs):
        seed = design.seed + rep
        if design.name == "load_scan":
            # This scan uses three new pairs per draw, with common arrivals scaled across loads.
            seed += (draw - 1) * design.pairs
            w = generate_network(seed, design.stages, design.width, 1., design.share, batches=design.batches)
            w = replace(w, source=w.source / load, horizon=w.horizon / load)
        else:
            w = generate_network(seed, design.stages, design.width, load, design.share, batches=design.batches)
        waits = [crossed(w, inputs(w, case, bank=banks[case[0]])).delay() for case in (alt, base)]
        delta = waits[0] - waits[1]
        groups = {"group": delta, "machine": delta[w.role != 2], "human": delta[w.role == 2]}
        paired.append([groups[metric].mean() for metric in design.metrics])
    return np.mean(paired, axis=0)


def refits():
    """Refit the behavioural profiles to 32 whole-participant bootstrap samples."""
    rng = np.random.default_rng(SEED)
    results = []
    for draw in range(1, 33):
        banks = {}
        for arm, t in observed().items():
            sample = subset(t, rng.integers(len(t.go), size=len(t.go)))
            if arm in ("B", "C"):
                banks[arm] = latent_profiles(sample, arm)[0]
        for design in REFIT_DESIGNS:
            for load in design.loads:
                effects = refit_contrast(design, load, draw, banks)
                for metric, effect in zip(design.metrics, effects):
                    results.append((design.name, load, design.pairs, design.contrast, metric, draw, effect))
    return pd.DataFrame(results, columns=["design", "load", "networks", "contrast", "metric", "draw", "difference_s"])


def summarize_refits(frame):
    grouped = frame.groupby(["design", "load", "networks", "contrast", "metric"]).difference_s
    summary = grouped.quantile([.025, .5, .975]).unstack().set_axis(["low_s", "median_s", "high_s"], axis=1)
    summary["refits"] = grouped.size()
    return summary


def main():
    rows, scores = [], {model: [] for model in ("M1", "M2", "M3")}
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 1)
    for arm, t in observed().items():
        rows.append(("replay_max_error_s", "replay", arm, replay(t, arm)))
        actual = (t.human + t.machine) * SECONDS
        standardized = .25 * actual[t.short].mean() + .75 * actual[~t.short].mean()
        rows.append(("single_node_group_delay_s", "observed", arm, standardized))

        order = rng.permutation(len(t.go))
        ntest = round(0.2 * len(order))
        test, train = subset(t, order[:ntest]), subset(t, order[ntest:])
        rows.extend([("training_n", "split", arm, len(train.go)), ("heldout_n", "split", arm, len(test.go))])
        individual, pooled = latent_profiles(train, arm)
        dynamic = dynamic_coefficients(train, arm, individual)
        for name, bank, beta in [("M1", pooled, None), ("M2", individual, None), ("M3", individual, dynamic)]:
            scores[name].append(heldout_scores(test, arm, bank, beta))

        individual, pooled = latent_profiles(t, arm, fit_rows=rows)
        pooled = np.repeat(pooled, len(individual), axis=0)
        dynamic = dynamic_coefficients(t, arm, individual)
        terms = ["intercept", "round", "previous_go", "previous_delay", "order_changed", "first_round"]
        rows.extend(("beta_" + term, "M3", arm, value) for term, value in zip(terms, dynamic))
        for name, bank, beta in [
            ("M0", pooled, None),
            ("M1", pooled, None),
            ("M2", individual, None),
            ("M3", individual, dynamic),
        ]:
            rows.append(("single_node_group_delay_s", name, arm, single_node(arm, bank, name, beta)))
    for name, groups in scores.items():
        loss, brier = np.concatenate(groups, axis=1).mean(axis=1)
        rows.extend([("heldout_log_loss", name, "ABC", loss), ("heldout_brier", name, "ABC", brier)])
    pd.DataFrame(rows, columns=["metric", "model", "condition", "estimate"]).to_csv(out / "behavior.csv", index=False)

    summarize_refits(refits()).to_csv(out / "refit_summary.csv")


if __name__ == "__main__":
    main()
