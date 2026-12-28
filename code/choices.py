"""Study 2 trait scores, held-out prediction and within-person execution timing."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing import DATA

SEED, REPS = 20261209, 20_000
TRAITS = ["trust", "aversion", "svo"]
# Slider positions 0–8, in the order presented on each item.
SELF = [
    [85] * 9,
    [85, 87, 89, 91, 93, 94, 96, 98, 100],
    [50, 54, 59, 63, 68, 72, 76, 81, 85],
    [50, 54, 59, 63, 68, 72, 76, 81, 85],
    [100, 94, 88, 81, 75, 69, 63, 56, 50],
    [100, 98, 96, 94, 93, 91, 89, 87, 85],
]
OTHER = [
    [85, 76, 68, 59, 50, 41, 33, 24, 15],
    [15, 19, 24, 28, 33, 37, 41, 46, 50],
    [100, 98, 96, 94, 93, 91, 89, 87, 85],
    [100, 89, 79, 68, 58, 47, 36, 26, 15],
    [50, 56, 63, 69, 75, 81, 88, 94, 100],
    [50, 54, 59, 63, 68, 72, 76, 81, 85],
]


def score_traits():
    people = pd.read_csv(DATA / "participants.csv").set_index("participant_id").sort_index()
    q = pd.read_csv(DATA / "questionnaire.csv").set_index("participant_id").loc[people.index]
    rows = []
    for scale, reverse in [("trust", [2]), ("aversion", [2, 3, 4])]:
        items = q[[f"{scale}_{j}" for j in range(1, 7)]].copy()
        for j in reverse:
            items[f"{scale}_{j}"] = 8 - items[f"{scale}_{j}"]
        people[scale] = items.mean(axis=1)
        for group, subset in [("ABC", items), ("C", items[people.condition.eq("C")])]:
            alpha = 6 / 5 * (1 - subset.var().sum() / subset.sum(axis=1).var())
            rows.append(dict(metric=scale + "_alpha", group=group, estimate=alpha))
    positions = q[[f"svo_{i}" for i in range(1, 7)]].to_numpy(dtype=int)
    self_points, other_points = [
        np.asarray(grid)[np.arange(6), positions].mean(axis=1) for grid in (SELF, OTHER)
    ]
    people["svo"] = np.degrees(np.arctan2(other_points - 50, self_points - 50))
    for col in TRAITS:
        arms = people.groupby("condition")[col]
        for arm, scores in arms:
            rows.append(dict(metric=col, group=arm, estimate=scores.mean(), sd=scores.std()))
        test = stats.f_oneway(*(scores for _, scores in arms))
        rows.append(dict(metric=col + "_omnibus_F", group="ABC", estimate=test.statistic, p=test.pvalue))
    return people, rows


def adjusted_models():
    """S6. Solve reduced normal equations after nuisance adjustment (Tables 9 and 10)."""
    rows = []
    for name, block in pd.read_csv(DATA / "adjusted.csv").groupby("model", sort=False):
        k = len(block)
        gram = block[["xx1", "xx2", "xx3"][:k]].to_numpy()
        score = block[["score1", "score2", "score3"][:k]].to_numpy()
        inv = np.linalg.inv(gram)
        beta = inv @ block.xy.to_numpy()
        cov = inv @ score @ inv.T
        df = block.df.iloc[0]
        odds = name == "persistent_go"
        dist = stats.norm if odds else stats.t(df)
        for term, b, se in zip(block.term, beta, np.sqrt(np.diag(cov))):
            ci = b + dist.ppf([0.025, 0.975]) * se
            value, low, high = np.exp([b, *ci]) if odds else (b, *ci)
            rows.append(
                dict(
                    metric=name + ("_OR" if odds else ""),
                    group=term,
                    estimate=value,
                    low=low,
                    high=high,
                    p=2 * dist.sf(abs(b / se)),
                )
            )
        if odds:
            lr = 2 * block.loglik_gain.iloc[0]
            rows.append(
                dict(metric="persistent_go_LR", group="traits", statistic=lr, df=k, p=stats.chi2.sf(lr, k))
            )
        elif k == 3:
            f = beta @ np.linalg.solve(cov, beta) / k
            rows.append(dict(metric=name + "_F", group="traits", statistic=f, df=df, p=stats.f.sf(f, k, df)))
    result = pd.DataFrame(rows)
    for family in [["end_trust", "confidence"], ["manual_ratings"]]:
        p = result.loc[result.metric.isin(family), "p"].sort_values()
        result.loc[p.index, "p_holm"] = np.minimum(1, np.maximum.accumulate(p * [2, 1]))
    return result


def validate_choice(frame, target, specs):
    """Held-out concordance within folds. A participant stays together across bootstrap repeats."""
    y = frame[target].to_numpy(dtype=int)
    pos, neg = [np.flatnonzero(y == k) for k in (1, 0)]
    position = np.empty_like(y)
    for ix in (pos, neg):
        position[ix] = np.arange(len(ix))
    pairs = np.zeros((len(pos), len(neg)))
    wins = {name: np.zeros_like(pairs) for name in specs}
    errors = {name: 0.0 for name in specs}
    null_error = 0.0
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED)
    for train, test in folds.split(frame, y):
        cell = np.ix_(position[test[y[test] == 1]], position[test[y[test] == 0]])
        pairs[cell] += 1
        null_error += ((y[test] - y[train].mean()) ** 2).sum()
        for name, columns in specs.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(penalty=None, max_iter=500, tol=1e-9))
            model.fit(frame.iloc[train][columns], y[train])
            pred = model.predict_proba(frame.iloc[test][columns])[:, 1]
            differences = pred[y[test] == 1, None] - pred[y[test] == 0]
            wins[name][cell] += (differences > 0) + 0.5 * (differences == 0)
            errors[name] += ((pred - y[test]) ** 2).sum()
    rng = np.random.default_rng(SEED)
    draws = {name: [] for name in specs}
    for start in range(0, REPS, 500):
        wp, wn = [
            rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=min(500, REPS - start)).astype(float)
            for ix in (pos, neg)
        ]
        den = ((wp @ pairs) * wn).sum(axis=1)
        for name in specs:
            draws[name].extend(((wp @ wins[name]) * wn).sum(axis=1) / den)
    rows = []
    for name in specs:
        low, high = np.quantile(draws[name], [0.025, 0.975])
        rows.append(
            dict(
                metric=target + "_auc",
                group=name,
                estimate=wins[name].sum() / pairs.sum(),
                low=low,
                high=high,
            )
        )
    if target == "all_rounds":
        for name, error in {**errors, "prevalence": null_error}.items():
            rows.append(dict(metric="all_rounds_brier", group=name, estimate=error / (20 * len(frame))))
    return rows


def persistence(trials, people):
    c = trials[trials.condition.eq("C")]
    data = people[people.condition.eq("C")].copy()
    long = c[~c.short]
    halves = long.pivot_table(index="participant_id", columns=long["round"].gt(10), values="go")
    data["early_rate"] = halves[False]
    data["second_half"] = halves[True].eq(1).astype(int)
    data["all_rounds"] = long.groupby("participant_id").go.min().astype(int)
    both = data.early_rate.eq(1)
    rows = []
    for label, group in [("early_always_go", data[both]), ("early_other", data[~both])]:
        rows.append(
            dict(
                metric="second_half_always_go",
                group=label,
                estimate=group.second_half.mean(),
                n=len(group),
                count=group.second_half.sum(),
            )
        )
    rows.extend(validate_choice(data, "all_rounds", {"traits": TRAITS}))
    rows.extend(
        validate_choice(
            data,
            "second_half",
            {
                "traits": TRAITS,
                "traits_early_rt": TRAITS + ["first_half_log_rt_z"],
                "early_rate": ["early_rate"],
                "traits_early_rt_and_rate": TRAITS + ["first_half_log_rt_z", "early_rate"],
            },
        )
    )
    rows.append(dict(metric="all_20_go_n", group="C", estimate=c.groupby("participant_id").go.min().sum()))
    rows.append(dict(metric="trust_aversion_r", group="C", estimate=data.trust.corr(data.aversion)))
    # Compare the same blocked Go action. Each participant contributes one recovery mean.
    recovery = long[long.go].groupby("participant_id").extra_delay_s.mean()
    flags = data.loc[recovery.index, "all_rounds"].eq(1)
    rng = np.random.default_rng(SEED)
    draws = []
    for label, sample in [("C_persistent", recovery[flags]), ("C_other", recovery[~flags])]:
        x = sample.to_numpy()
        rows.append(dict(metric="long_go_recovery_s", group=label, estimate=x.mean(), n=len(x)))
        draws.append(np.r_[x.mean(), x[rng.integers(len(x), size=(REPS, len(x)))].mean(axis=1)])
    difference = draws[0] - draws[1]
    low, high = np.quantile(difference[1:], [0.025, 0.975])
    rows.append(
        dict(
            metric="long_go_recovery_s",
            group="C_persistent_minus_other",
            estimate=difference[0],
            low=low,
            high=high,
        )
    )
    return rows


def timing(trials):
    """Residualize within person × state × choice and remove separate round trends in B and C."""
    q = trials[trials.condition.isin(["B", "C"]) & trials.input_lag_s.notna()].copy()
    if not q.log_rt_deviation.notna().all():
        raise ValueError("Missing within-cell choice-time deviation on a manual trial")
    q["x"] = q.log_rt_deviation
    q["r"] = (q["round"] - 10.5) / 5
    q["y"] = q.extra_delay_s
    grouped = q.groupby(["participant_id", "state", "choice"])
    within = q[["x", "y", "r"]] - grouped[["x", "y", "r"]].transform("mean")
    adjusted = within[["x", "y"]].copy()
    for idx in q.groupby("condition").groups.values():
        r = within.loc[idx, "r"]
        adjusted.loc[idx] -= np.outer(r, (r @ adjusted.loc[idx]) / (r @ r))
    x, y = adjusted.x, adjusted.y
    slope = (x @ y) / (x @ x)
    scores = (x * (y - slope * x)).groupby(q.participant_id).sum()
    n, g = len(q), len(scores)
    # Finite-sample correction includes the absorbed cell intercepts and three slopes.
    correction = g / (g - 1) * (n - 1) / (n - grouped.ngroups - 3)
    se = np.sqrt(correction * (scores @ scores)) / (x @ x)
    delta = stats.t.ppf(0.975, g - 1) * se
    result = dict(
        metric="within_person_rt_slope_s",
        group="BC",
        estimate=slope,
        low=slope - delta,
        high=slope + delta,
        p=2 * stats.t.sf(abs(slope / se), g - 1),
        n=g,
        count=n,
    )
    return result
