# Private machine coordination can impose systemic costs on humans and machines

Replication data and Python code for the manuscript by Minghao Shi, Zuhong Liu and Ronggang Zhou.

## Reproduce the results

Use Python 3.11. From this directory, run the following commands in an environment with the dependencies listed in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

The script computes the theoretical benchmarks, analyses the human data, fits and validates the behavioural models, and summarises the archived paired network runs. It writes tables to `results/tables/` and 19 individual vector PDFs to `results/figures/`. Each panel has its own script in `code/figures/`, covering **1b–d, 2b–c, 3a–d, 4b–g and 5a–d**. After building the tables, use `python code/plot_figures.py 3d` to redraw panel 3d, or `python code/plot_figures.py` for all panels.

## Data and materials

| File | Observation and contents |
| --- | --- |
| `data/participants.csv` | One row per participant. Protocol A is intent-responsive, B uses a private machine plan, and C shows the committed plan to the participant before choice. |
| `data/human_trials.csv` | One row per completed round of the first formal block. The 598 participants (A = 200, B = 197, C = 201) contributed 20 rounds each. Includes state, action, machine and human delay, manual input latency where applicable, and whether completion involved a retry. |
| `data/questionnaire.csv` | One row per participant. Includes all 18 pre-task responses (trust propensity, algorithm aversion and social value orientation) and the trust and confidence ratings at the end of round 20. |
| `data/simulation_results.csv` | Paired simulation outputs by experiment, design setting and network replicate. Each experiment uses a subset of the columns. Replicate indices identify matched networks within the corresponding design. |
| `data/sensitivity.csv` | Paired network outcomes for the reported checks on the human-delay weight and alternative human response profiles. |
| `data/data_dictionary.csv` | Field definitions, units, coding, original Chinese questionnaire items and social value orientation response options. |
| `materials/instructions.pdf` | A transcription of the Chinese driving tutorial, the two comprehension questions and examples of the protocol screens. |

`participant_id` links the three human-data files. The round number preserves the order of choices for learning and held-out prediction. Delay variables are elapsed seconds within the experimental task. Human delay runs from release to entry, and machine delay sums the corresponding delays of AV1 and AV2. The human's crossing duration contributes to the feedback displayed after the round. Group delay is the sum of machine and human delay. Manual input latency measures the interval from control readiness to a restart or recovery request and is blank for an unimpeded Go action.

The first two pre-task scales are means of their six items after the reverse scoring indicated in the dictionary. For social value orientation, convert each of the six choices to its self/other payoff pair, average each payoff across choices, and calculate `degrees(atan2(mean_other - 50, mean_self - 50))`.

## Analyses

| Manuscript section | Code | Computation |
| --- | --- | --- |
| Study 1, Fig. 1 | `model.py` | Compute earliest legal delays, the value of timely information and the frontier over uninformed rules. The experimental benchmark uses a short-state probability of 0.25 and a 3.6 s AV2 duration. |
| Study 2, Figs. 2–3 | `preprocessing.py`, `human_analysis.py` | Derive trial outcomes, state-standardized means, protocol contrasts, choice and execution components, learning estimates and questionnaire comparisons. The primary standardized analyses average over trials within each state and then apply the design weights 0.25 and 0.75. Their confidence intervals resample whole participants within protocol 20,000 times. The raw group-delay comparisons use participant means and Welch tests with Holm adjustment. |
| Study 3, behavioural validation | `behavior.py` | Fit protocol and participant response distributions from the human trials, score sequential predictions on 119 held-out participants, replay the 11,960 observed trials through the event engine, and compare generated single-node delays with the experiment. |
| Study 3, Figs. 4–5 | `network.py`, `simulation.py` | Simulate service, decisions and transfers in three-lane networks. Analyse the paired runs for capacity loss, behavioural mechanisms, load thresholds, spillovers, transparency gains and human-inclusive scheduling. The behavioural agents use empirical response distributions and scheduling rules. |
| Study 3, sensitivity analyses | `sensitivity.py` | Compare scheduling weights and behavioural profiles on the same network realizations. |

Fig. 2b applies the 0.25/0.75 state weights to each participant's within-state means. Fig. 3d uses the state-standardized C minus B contrast. For Study 3, the paired Fieller intervals in Figs. 4b and 5a retain the covariance of each ratio's numerator and denominator. The load scans and bystander comparisons use simultaneous multiplier intervals. Fig. 5d uses Bonferroni-adjusted paired t intervals. The peak locations, mean absolute prediction error and Fig. 5c crossover intervals use a paired network bootstrap.

The five default output tables are `theory.csv`, `human.csv`, `behavior.csv`, `simulation.csv` and `sensitivity.csv`. Reference values include a theoretical transparency gain of 1.575 s per trial, state-standardized group delays of 6.701, 8.385 and 8.016 s per trial in A, B and C, and an M2 held-out Brier score of 0.0957. At 30% machine penetration, the primary network scan gives an M2 capacity loss of 11.19% for B relative to A.

### Regenerate network runs

The default run reads the archived network outcomes. To execute the event simulator and compare newly generated values with the archive for one design row, use

```sh
python code/simulation.py --replay capacity --rep 0 --limit 1
```

Use `--replay all` to check the full design. This reruns the simulations and can take substantially longer than the default analysis. Network sizes in the design range up to 16,384 nodes.

Run `python code/behavior.py --refits` for the supplementary uncertainty analysis. It refits the participant profiles in 32 bootstrap samples and evaluates each refit on 20 paired networks. Its output is `results/tables/refits.csv`.

For the separate sensitivity designs, `python code/sensitivity.py --help` lists the replay options. All commands run locally from the supplied CSV files.
