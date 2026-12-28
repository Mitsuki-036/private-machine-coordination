# Private machine coordination imposes systemic costs through human behavioural friction

Analysis code and data for the manuscript by Minghao Shi, Zuhong Liu and Ronggang Zhou.

## Run

Use Python 3.11 in a fresh environment. From the extracted package directory run

```sh
python -m pip install -r requirements.txt
python run_all.py
```

All analyses run locally. The scripts create eight CSV tables under `results/tables/`. Seeds are set in the code. The default run includes 32 participant bootstrap refits and uses the archived network outcomes for the main scans and sensitivity analyses.

| Analysis | Code in `code/` | Output in `results/tables/` |
| --- | --- | --- |
| Study 1, equations 1–3 and S3–S4. Machine bounds, immediate schedules and transparency gains | `model.py` | `theory.csv`, `frontier.csv`, `bounds.csv` |
| Study 2, main results, Extended Data 1 and S5–S6. Raw and standardized comparisons, choice and execution decomposition, learning, questionnaire scores and prediction | `preprocessing.py`, `human_analysis.py`, `choices.py` | `human.csv` |
| Behavioural models, S7 and S9. Sequential prediction, single-node validation, trial replay and uncertainty in fitted profiles | `behavior.py`, `network.py` | `behavior.csv`, `refit_summary.csv` |
| Study 3, main results and Extended Data 2–4. Paired network estimates, mechanisms, peak locations, spillovers and scheduling | `simulation.py`, `network.py` | `simulation.csv` |
| Scheduling weights and alternative behavioural profiles | `sensitivity.py` | `sensitivity.csv` |

## Human data

`participant_id` links `participants.csv`, `human_trials.csv` and `questionnaire.csv` in `data/`. Each participant completed 20 rounds. Protocol A responds to human intent (200 participants), B uses a private machine plan (197) and C discloses the plan before choice (201). The questionnaire contains 18 pre-task responses and two final ratings. `data_dictionary.csv` defines the fields, units, item coding and social value orientation options.

Round numbers preserve choice order. Entry delays and manual input lags are task outcomes in seconds. For the analyses of pre-release choice time, the release includes a standardized first-half summary for C and within-person, state and action deviations on 6,300 manual trials in B and C. Raw choice times and collection records are excluded. Prediction uses 20 repeats of five-fold cross-validation with scaling fitted in each training fold.

The preregistered contrasts use each participant's raw mean and Holm-adjusted Welch tests. Main estimates pool trials by protocol and state, then weight the short and long states by 0.25 and 0.75. Bootstrap intervals use 20,000 participant resamples within protocols. In `human.csv`, suffixes `_s`, `_pct` and `_pp` denote seconds, percentages and percentage points.

### Supplementary adjusted estimates

`adjusted.csv` contains aggregate cross-products for the adjusted models in Supplementary Tables 9 and 10. Other covariates have been projected out. The code recovers the reported coefficients and uncertainty from these blocks. The original individual-level adjustment fits and comparisons requiring raw choice times or excluded metadata cannot be repeated from the public files.

- `persistent_go` uses the final logistic working equations for persistent long-state Go in C. `end_trust` and `confidence` compare final ratings by persistence in C with HC3 standard errors.
- `manual_traits` and `manual_ratings` model extra delay on manual trials. `gap_adjusted`, `gap_subset` (394 participants), `gap_with_rt` and `moderation` use state-weighted B and C trials. Standard errors are clustered by participant.

## Network data and optional replay

`simulation_results.csv` and `sensitivity.csv` retain outcomes by design and paired network replicate. Pair within a design using `rep`. `simulation.csv` identifies the interval method for each estimate. Ratios use paired Fieller intervals. Load and bypass comparisons use simultaneous Gaussian multiplier bands. High-load savings use Bonferroni-adjusted paired t intervals. Breakpoint and peak uncertainty use paired network resampling.

To regenerate and check one capacity outcome or a subset of the sensitivity experiments, run

```sh
python code/simulation.py --replay capacity --rep 0 --limit 1
python code/sensitivity.py --replay all --rep 0
```

Use `python code/simulation.py --replay all` and `python code/sensitivity.py --replay all` to check all archived rows. Full replay takes substantially longer than the default analysis. The largest design has 16,384 nodes.

## Reference values

- The ideal transparency gain is 1.575 s per trial. State-standardized group delays are 6.701, 8.385 and 8.016 s in A, B and C.
- First-half long-state choices predict second-half persistence in C with AUC 0.934. M2 predicts choices in 119 held-out participants with a Brier score of 0.0957.
- At 30% machine penetration, the primary scan gives an M2 capacity loss of 11.19% for B relative to A.
