"""Study 2. Participant-cluster bootstrap and preregistered raw-delay comparisons."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, nct, t, ttest_1samp, ttest_ind

from choices import adjusted_models, persistence, score_traits, timing
from preprocessing import DATA, ROOT, load_trials


SEED, RESAMPLES = 20261126, 20_000
DELAYS = ["machine_delay_s", "human_delay_s", "group_delay_s"]
PARTS = ["ideal_s", "short_wait_s", "long_go_s", "extra_delay_s"]
CONTRASTS = [("B", "A"), ("C", "B"), ("C", "A")]


def pooled(cell, ids, weights, columns):
    """Compute trial-weighted means in a cell after resampling whole people."""
    group = cell.groupby("participant_id")
    totals = group[columns].sum().assign(n=group.size()).reindex(ids, fill_value=0)
    sampled = weights @ totals.to_numpy(dtype=float)
    if (sampled[:, -1] == 0).any():
        raise ValueError("No trials in a resampled cell.")
    means = pd.DataFrame(sampled[:, :-1] / sampled[:, -1:], columns=columns)
    # Preserve exact point masses in states where the schedule fixes the outcome.
    for col in columns:
        if cell[col].nunique() == 1:
            means[col] = float(cell[col].iloc[0])
    return means


def state_means(data, ids, weights, columns):
    short = pooled(data[data.short], ids, weights, columns)
    long = pooled(data[~data.short], ids, weights, columns)
    return short, long, 0.25 * short + 0.75 * long


def split_half_r(q, ids, weights):
    halves = (
        q[~q.short].pivot_table(index="participant_id", columns=q["round"].gt(10), values="go").reindex(ids)
    )
    both = halves.notna().all(axis=1)
    x, y = halves.loc[both].to_numpy(dtype=float).T
    w = weights[:, both]
    ex, ey, exx, eyy, exy = (w @ np.column_stack([x, y, x * x, y * y, x * y]) / w.sum(axis=1)[:, None]).T
    return (exy - ex * ey) / np.sqrt((exx - ex * ex) * (eyy - ey * ey))


def estimates(trials):
    rng = np.random.default_rng(SEED)
    arms, execution, profiles, half_changes, learning, rows = {}, {}, {}, {}, {}, []

    def record(metric, group, values):
        values = np.asarray(values)
        low, high = np.quantile(values[1:], [0.025, 0.975])
        rows.append(dict(metric=metric, group=group, estimate=values[0], low=low, high=high))

    for arm, q in trials.groupby("condition", sort=True):
        ids = np.sort(q.participant_id.unique())
        n = len(ids)
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)])
        metrics = DELAYS + ["go"]
        if arm in "BC":
            q = q.assign(
                ideal_s=np.where(q.short, 2.7, 7.2),
                short_wait_s=6.3 * (q.short & ~q.go),
                long_go_s=2.4 * (~q.short & q.go),
            )
            np.testing.assert_allclose(q[PARTS].sum(axis=1), q.group_delay_s, atol=1e-7)
            metrics += PARTS
        short, long, fixed = state_means(q, ids, w, metrics)
        arm_stats = {col: fixed[col] for col in DELAYS}
        arm_stats.update(short_group_delay_s=short.group_delay_s, long_group_delay_s=long.group_delay_s)
        record("long_go_split_half_r", arm, split_half_r(q, ids, w))
        arm_stats.update(
            short_go_pct=100 * short.go,
            long_go_pct=100 * long.go,
            long_wait_pct=100 * (1 - long.go),
            discrimination_pp=100 * (short.go - long.go),
        )
        if arm in "BC":
            arm_stats.update({col: fixed[col] for col in PARTS})
            arm_stats["long_state_share_of_excess_pct"] = (
                75 * (long.group_delay_s - long.ideal_s) / (fixed.group_delay_s - fixed.ideal_s)
            )
            arm_stats["total_excess_s"] = fixed.group_delay_s - fixed.ideal_s
            arm_stats["choice_mismatch_s"] = fixed.long_go_s + fixed.short_wait_s
            execution[arm] = {}
            profiles[arm] = {}
            persistent = q[~q.short].groupby("participant_id").go.all()
            q = q.assign(persistent=q.participant_id.map(persistent).astype(float))
            for state, cell in q.groupby("state"):
                state_go = short.go if state == "short" else long.go
                for choice, selected in cell.groupby("choice"):
                    share = state_go if choice == "Go" else 1 - state_go
                    lag = pooled(selected, ids, w, ["extra_delay_s"]).extra_delay_s
                    execution[arm][state, choice] = (share, lag)
                share = pooled(cell, ids, w, ["persistent"]).persistent
                for flag, selected in cell.groupby("persistent"):
                    lag = pooled(selected, ids, w, ["extra_delay_s"]).extra_delay_s
                    profiles[arm][state, flag] = (share if flag else 1 - share, lag)
        for col, values in arm_stats.items():
            record(col, arm, values)
        arms[arm] = arm_stats

        # Linear slopes over twenty standardized round means and a pooled endpoint contrast.
        columns = ["go", "human_delay_s", "group_delay_s"]
        rounds = [state_means(r, ids, w, columns)[2] for _, r in q.groupby("round")]
        x = np.arange(20) - 9.5
        slope = np.tensordot(5 * x / (x @ x), np.stack(rounds), axes=1)
        early, late = [
            state_means(cell, ids, w, ["go"])[2].go for cell in (q[q["round"] <= 5], q[q["round"] >= 16])
        ]
        learning[arm] = dict(
            wait_change_per_5_rounds_pp=-100 * slope[:, 0],
            human_delay_change_per_5_rounds_s=slope[:, 1],
            group_delay_change_per_5_rounds_s=slope[:, 2],
            wait_last5_minus_first5_pp=100 * (early - late),
        )
        for col, values in learning[arm].items():
            record(col, arm, values)
        if arm in "BC":
            half = [
                state_means(r, ids, w, ["go", "group_delay_s", "extra_delay_s"])
                for _, r in q.groupby(q["round"].gt(10))
            ]
            (s1, l1, d1), (s2, l2, d2) = half
            half_changes[arm] = {
                "discrimination_last10_minus_first10_pp": 100 * ((s2.go - l2.go) - (s1.go - l1.go)),
                "group_delay_last10_minus_first10_s": d2.group_delay_s - d1.group_delay_s,
                "execution_first10_s": d1.extra_delay_s,
                "execution_last10_s": d2.extra_delay_s,
                "execution_last10_minus_first10_s": d2.extra_delay_s - d1.extra_delay_s,
            }
            for metric, values in half_changes[arm].items():
                record(metric, arm, values)
            if arm == "C":
                record("long_go_last10_pct", arm, 100 * l2.go)

    for hi, lo in CONTRASTS:
        metrics = ["group_delay_s"] if (hi, lo) == ("C", "A") else arms[lo]
        for metric in metrics:
            if metric in arms[hi]:
                record(metric, hi + "-" + lo, arms[hi][metric] - arms[lo][metric])
    a, b, c = arms["A"], arms["B"], arms["C"]
    record(
        "human_cost_per_machine_second_saved",
        "B-A",
        (b["human_delay_s"] - a["human_delay_s"]) / (a["machine_delay_s"] - b["machine_delay_s"]),
    )
    record("group_delay_increase_pct", "B-A", 100 * (b["group_delay_s"] / a["group_delay_s"] - 1))
    for col, values in learning["B"].items():
        record(col, "B-A", values - learning["A"][col])
    for metric in half_changes["C"]:
        record(metric, "C-B", half_changes["C"][metric] - half_changes["B"][metric])
    record(
        "long_minus_short_group_delay_s",
        "C-B",
        (c["long_group_delay_s"] - b["long_group_delay_s"])
        - (c["short_group_delay_s"] - b["short_group_delay_s"]),
    )
    record("gain_pct", "B-C", 100 * (b["group_delay_s"] - c["group_delay_s"]) / 1.575)
    saving = b["short_wait_s"] + b["long_go_s"] - c["short_wait_s"] - c["long_go_s"]
    record("choice_saving_s", "B-C", saving)
    record("offset_pct", "C-B", 100 * (c["extra_delay_s"] - b["extra_delay_s"]) / saving)
    mix, within = 0.0, 0.0
    for (state, choice), (pb, mb) in execution["B"].items():
        pc, mc = execution["C"][state, choice]
        weight = 0.25 if state == "short" else 0.75
        mix += weight * (pc - pb) * (mc + mb) / 2
        cell_effect = weight * (pc + pb) * (mc - mb) / 2
        within += cell_effect
        if state == "long" or choice == "Wait":
            record("execution_within_" + state + "_" + choice.lower() + "_s", "C-B", cell_effect)
    record("execution_choice_mix_s", "C-B", mix)
    record("execution_within_action_s", "C-B", within)
    mix, within = 0.0, 0.0
    by_profile = {0: 0.0, 1: 0.0}
    for (state, flag), (pb, mb) in profiles["B"].items():
        pc, mc = profiles["C"][state, flag]
        prob = 0.25 if state == "short" else 0.75
        mix += prob * (pc - pb) * (mc + mb) / 2
        within += prob * (pc + pb) * (mc - mb) / 2
        by_profile[flag] += prob * mc
    record("execution_profile_mix_s", "C-B", mix)
    record("execution_within_profile_s", "C-B", within)
    record("execution_persistent_minus_other_s", "C", by_profile[1] - by_profile[0])
    return pd.DataFrame(rows)


def descriptives(trials):
    # Planned equal-size two-sample test, d = 0.40 and two-sided alpha = 0.025.
    n = 200
    df, delta = 2 * n - 2, 0.40 * np.sqrt(n / 2)
    critical = t.ppf(1 - 0.025 / 2, df)
    power = nct.sf(critical, df, delta) + nct.cdf(-critical, df, delta)
    rows = [dict(metric="planned_power", group="two_protocols", estimate=power, n=n)]
    for arm, q in trials.groupby("condition"):
        long = q.loc[~q.short].groupby("participant_id").go.mean()
        measures = dict(
            n_people=q.participant_id.nunique(),
            n_trials=len(q),
            n_retried=int(q.retried.sum()),
            n_short=int(q.short.sum()),
            n_short_go=int((q.short & q.go).sum()),
            n_long_wait=int((~q.short & ~q.go).sum()),
        )
        if arm in "BC":
            measures.update(
                always_go_long_pct=100 * long.eq(1).mean(), always_wait_long_pct=100 * long.eq(0).mean()
            )
            for name, values in {
                "raw_ideal_s": np.where(q.short, 2.7, 7.2),
                "raw_short_wait_s": 6.3 * (q.short & ~q.go),
                "raw_long_go_s": 2.4 * (~q.short & q.go),
                "raw_extra_delay_s": q.extra_delay_s,
            }.items():
                measures[name] = np.mean(values)
        if arm == "C":
            for pct in [25, 50, 75]:
                measures[f"individual_long_go_q{pct}_pct"] = 100 * long.quantile(pct / 100)
        if arm == "B":
            # Manual input becomes available 0.9 s after release on Wait and 3.6 s on blocked Go.
            short_wait = q[q.short & ~q.go]
            long_go = q[~q.short & q.go]
            measures.update(
                short_wait_request_s=0.9 + short_wait.input_lag_s.mean(),
                short_wait_entry_s=short_wait.human_delay_s.mean(),
                short_wait_blocked_arrivals_n=(3.0 + short_wait.input_lag_s < 6.3).sum(),
                long_go_request_s=3.6 + long_go.input_lag_s.mean(),
                long_go_entry_s=long_go.human_delay_s.mean(),
            )
        rows.extend(dict(metric=key, group=arm, estimate=val) for key, val in measures.items())
    chi2, p, _, _ = chi2_contingency(pd.crosstab(trials.condition, trials.short))
    rows.append(dict(metric="state_frequency_chi2", group="ABC", estimate=chi2, p=p))
    return pd.DataFrame(rows)


def welch_row(metric, hi, lo, values):
    test = ttest_ind(values[hi], values[lo], equal_var=False)
    ci = test.confidence_interval()
    return dict(
        group=hi + "-" + lo,
        metric=metric,
        estimate=values[hi].mean() - values[lo].mean(),
        low=ci.low,
        high=ci.high,
        p=test.pvalue,
        statistic=test.statistic,
        df=test.df,
        se=np.sqrt(values[hi].var() / len(values[hi]) + values[lo].var() / len(values[lo])),
    )


def participant_tests(trials):
    """Welch intervals. The two preregistered group-delay tests form one Holm family."""
    raw = trials.groupby(["condition", "participant_id"])[DELAYS].mean()
    rows = [welch_row("raw_" + col, hi, lo, raw[col]) for col in DELAYS for hi, lo in CONTRASTS]
    for arm, q in raw.groupby(level="condition"):
        rows.extend(dict(metric="raw_" + col, group=arm, estimate=q[col].mean()) for col in DELAYS)
    result = pd.DataFrame(rows)
    planned = result[result.metric.eq("raw_group_delay_s") & result.group.isin(["B-A", "C-B"])].sort_values(
        "p"
    )
    result.loc[planned.index, "p_holm"] = np.minimum(1.0, np.maximum.accumulate(planned.p * np.array([2, 1])))
    gain = welch_row("raw_gain_pct", "B", "C", raw.group_delay_s * 100 / 1.575)
    result = pd.concat([result, pd.DataFrame([gain])], ignore_index=True)
    people = trials[["participant_id", "condition"]].drop_duplicates()
    ratings = pd.read_csv(DATA / "questionnaire.csv").merge(
        people, on="participant_id", validate="one_to_one"
    )
    ratings = ratings.set_index(["condition", "participant_id"])
    end = [
        welch_row(col, hi, lo, ratings[col])
        for col in ["coordination_trust", "assessment_confidence"]
        for hi, lo in CONTRASTS[:2]
    ]
    for col in ["coordination_trust", "assessment_confidence"]:
        for arm, mean in ratings[col].groupby(level="condition").mean().items():
            end.append(dict(group=arm, metric=col, estimate=mean, sd=ratings.loc[arm, col].std()))
    return pd.concat([result, pd.DataFrame(end)])


def response_history(trials):
    """Use adjacent first-attempt trials for the B feedback comparison."""
    b = trials[trials.condition.eq("B")].sort_values(["participant_id", "round"])
    previous = b.groupby("participant_id")[["go", "short", "retried"]].shift()
    pairs = b[b.retried.eq(0) & previous.retried.eq(0) & previous.go.eq(True)].copy()
    pairs["previous_short"] = previous.short
    pairs["wait_pct"] = 100 * (~pairs.go)
    rates = pairs.pivot_table(index="participant_id", columns="previous_short", values="wait_pct").dropna()
    rows = [
        dict(metric="next_wait_pct", group=label, estimate=rates[short].mean(), n=len(rates))
        for short, label in [(False, "B_after_blocked_go"), (True, "B_after_unimpeded_go")]
    ]

    def paired(name, arm, changes):
        test = ttest_1samp(changes, 0.0)
        ci = test.confidence_interval()
        rows.append(
            dict(
                metric=name,
                group=arm,
                estimate=changes.mean(),
                low=ci.low,
                high=ci.high,
                p=test.pvalue,
                n=len(changes),
            )
        )

    paired("next_wait_blocked_minus_unimpeded_pp", "B", rates[False] - rates[True])
    b = b.assign(wait_pct=100 * (~b.go))
    x = np.arange(20) - 9.5
    for metric in ["wait_pct", "group_delay_s"]:
        person = b.pivot(index="participant_id", columns="round", values=metric)
        paired("raw_" + metric + "_per_5_rounds", "B", 5 * person @ x / (x @ x))
    c = trials[trials.condition.eq("C")]
    halves = c.pivot_table(index="participant_id", columns=c["round"].gt(10), values="group_delay_s")
    paired("raw_group_delay_last10_minus_first10_s", "C", halves[True] - halves[False])
    long = c[~c.short].copy()
    long["x"] = (long["round"] - 10.5) / 5
    long["y"] = 100 * long.go
    by_person = long.groupby("participant_id")
    centered = long[["x", "y"]] - by_person[["x", "y"]].transform("mean")
    x, y = centered.x, centered.y
    slope = (x @ y) / (x @ x)
    scores = (x * (y - x * slope)).groupby(long.participant_id).sum()
    n, g = len(long), len(scores)
    se = np.sqrt((scores @ scores) * g / (g - 1) * (n - 1) / (n - g - 1)) / (x @ x)
    margin = t.ppf(0.975, g - 1) * se
    rows.append(
        dict(
            metric="long_go_change_per_5_rounds_pp",
            group="C",
            estimate=slope,
            low=slope - margin,
            high=slope + margin,
            p=2 * t.sf(abs(slope / se), g - 1),
        )
    )
    for block, series in long.groupby((long["round"] - 1) // 5).y:
        rows.append(
            dict(
                metric=f"long_go_rounds_{5 * block + 1}_{5 * block + 5}_pct",
                group="C",
                estimate=series.mean(),
            )
        )
    return pd.DataFrame(rows)


def retry_sensitivity(trials):
    rng = np.random.default_rng(SEED)
    arms = {}
    for arm, q in trials[trials.retried.eq(0)].groupby("condition"):
        ids = np.sort(q.participant_id.unique())
        n = len(ids)
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)])
        arms[arm] = state_means(q, ids, w, ["group_delay_s", "extra_delay_s"])[2]
    ba, cb = arms["B"] - arms["A"], arms["C"] - arms["B"]
    rows = []
    for metric, group, series in [
        ("group_delay_s", "B-A", ba.group_delay_s),
        ("group_delay_s", "C-B", cb.group_delay_s),
        ("extra_delay_s", "C-B", cb.extra_delay_s),
        ("gain_pct", "B-C", -100 * cb.group_delay_s / 1.575),
    ]:
        low, high = np.quantile(series.iloc[1:], [0.025, 0.975])
        rows.append(
            dict(metric="first_attempt_" + metric, group=group, estimate=series.iloc[0], low=low, high=high)
        )
    return pd.DataFrame(rows)


def main():
    trials = load_trials()
    people, rows = score_traits()
    rows.extend(persistence(trials, people))
    rows.append(timing(trials))
    results = pd.concat(
        [
            estimates(trials),
            participant_tests(trials),
            descriptives(trials),
            response_history(trials),
            retry_sensitivity(trials),
            adjusted_models(),
            pd.DataFrame(rows),
        ],
        ignore_index=True,
    )
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "human.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
