"""Study 2. Participant-cluster bootstrap and preregistered raw-delay comparisons."""

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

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
    arms, execution, half_changes, rows = {}, {}, {}, []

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
            long_wait_pct=100 * (1 - long.go),
            discrimination_pp=100 * (short.go - long.go),
        )
        if arm in "BC":
            arm_stats.update({col: fixed[col] for col in PARTS})
            record(
                "long_state_share_of_excess_pct",
                arm,
                75 * (long.group_delay_s - long.ideal_s) / (fixed.group_delay_s - fixed.ideal_s),
            )
            execution[arm] = {}
            for state, cell in q.groupby("state"):
                state_go = short.go if state == "short" else long.go
                for choice, selected in cell.groupby("choice"):
                    share = state_go if choice == "Go" else 1 - state_go
                    lag = pooled(selected, ids, w, ["extra_delay_s"]).extra_delay_s
                    execution[arm][state, choice] = (share, lag)
        for col, values in arm_stats.items():
            record(col, arm, values)
        arms[arm] = arm_stats

        if arm == "B":
            # OLS slope of the twenty state-standardized round means, per five trials.
            rounds = [state_means(r, ids, w, ["go", "group_delay_s"])[2] for _, r in q.groupby("round")]
            x = np.arange(20) - 9.5
            slope = np.tensordot(5 * x / (x @ x), np.stack(rounds), axes=1)
            record("wait_change_per_5_rounds_pp", arm, -100 * slope[:, 0])
            record("group_delay_change_per_5_rounds_s", arm, slope[:, 1])
        if arm in "BC":
            half = [state_means(r, ids, w, ["go", "group_delay_s"]) for _, r in q.groupby(q["round"].gt(10))]
            (s1, l1, d1), (s2, l2, d2) = half
            half_changes[arm] = {
                "discrimination_last10_minus_first10_pp": 100 * ((s2.go - l2.go) - (s1.go - l1.go)),
                "group_delay_last10_minus_first10_s": d2.group_delay_s - d1.group_delay_s,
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
    b, c = arms["B"], arms["C"]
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
        within += weight * (pc + pb) * (mc - mb) / 2
    record("execution_choice_mix_s", "C-B", mix)
    record("execution_within_action_s", "C-B", within)
    return pd.DataFrame(rows)


def descriptives(trials):
    rows = []
    for arm, q in trials.groupby("condition"):
        long = q.loc[~q.short].groupby("participant_id").go.mean()
        measures = dict(
            n_people=q.participant_id.nunique(),
            n_trials=len(q),
            n_retried=int(q.retried.sum()),
            n_short=int(q.short.sum()),
        )
        if arm == "C":
            measures.update(
                always_go_long_pct=100 * long.eq(1).mean(), always_wait_long_pct=100 * long.eq(0).mean()
            )
        rows.extend(dict(metric=key, group=arm, estimate=val) for key, val in measures.items())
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
    )


def participant_tests(trials):
    """Welch intervals. The two preregistered group-delay tests form one Holm family."""
    raw = trials.groupby(["condition", "participant_id"]).group_delay_s.mean()
    rows = [welch_row("raw_group_delay_s", hi, lo, raw) for hi, lo in CONTRASTS[:2]]
    result = pd.DataFrame(rows).sort_values("p")
    result["p_holm"] = np.minimum(1.0, np.maximum.accumulate(result.p * np.array([2, 1])))
    people = trials[["participant_id", "condition"]].drop_duplicates()
    ratings = pd.read_csv(DATA / "questionnaire.csv").merge(
        people, on="participant_id", validate="one_to_one"
    )
    ratings = ratings.set_index(["condition", "participant_id"])
    end = [welch_row(col, "C", "B", ratings[col]) for col in ["coordination_trust", "assessment_confidence"]]
    for col in ["coordination_trust", "assessment_confidence"]:
        for arm, mean in ratings[col].groupby(level="condition").mean().items():
            end.append(dict(group=arm, metric=col, estimate=mean))
    return pd.concat([result, pd.DataFrame(end)])


def main():
    trials = load_trials()
    results = pd.concat(
        [estimates(trials), participant_tests(trials), descriptives(trials)], ignore_index=True
    )
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "human.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
