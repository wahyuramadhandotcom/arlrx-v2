# Stage 5: analysis of the confirmation and comparison of a re-run (step 6c)

Decision D26. Code: `src/arlrx2/confirm_eval.py`, `tools/s5_20_confirm_analyse.py` (analysis),
`tools/s5_90_compare_rerun.py` (re-run), checks `tools/s5_21_analysis_check.py`. The driver
`tools/s5_run_confirm.py` runs the analysis after the last job. Items marked *proposal* in D26 were
approved in D26b and are written into `prereg-v2` as fixed rules.

## 1. Registered tests

Unit of test: each confirmation dataset (DFF, IRPD, SPR). Three hypotheses, nine tests.

| | Comparison (full model against ...) | Differs in | Supported if |
|---|---|---|---|
| H1 | LightGBM with the same inputs (row `S-direct`) | whole model | statistic below 0 |
| H2 | full model with the published linear first stage (`B-linear`) | first stage only | statistic below 0 |
| H3 | full model with the per-series scalar gate (`A-scalar`) | gate only | statistic below log(1.005) (non-inferiority, 0.5 %) |

**Statistic.** In one cell (dataset x split): mean over series of log(RMSE full / RMSE
comparator) on the test rows, outcomes on the original scale, forecasts clipped at 0, planned
closures 0 (the rules of Stage 3). This is the log ratio of the geometric means of the series
RMSSE, because the scale of a series cancels. Decisive value: mean over the primary split and
the four rolling origins (D15). Sensitivity: primary split alone.

**Inference.** Two-way bootstrap over series and blocks (7 days; 4 weeks for DFF), 2,000
replicates, seed 20261221. Series weights depend only on the number of series and the seed, so
the five splits of a dataset share them and a series is one unit. All comparisons in a cell
use the same draws. One-sided p value = share of replicates at or above the bound. Holm's
step-down procedure over the nine tests at alpha = 0.05; a test is **supported if its
Holm-adjusted p value is at most 0.05**. Without the correction this is exactly the condition
that the one-sided 95 % limit (order statistic x_(1900) of 2,000) lies below the bound; the
tables show the limit, the p value and the Holm-adjusted p value.

**Undefined ratios (D26b).** A series without test rows, or with zero error under one of
the two forecasts, has no defined log ratio. It is left out of that comparison on both sides
and counted (`n_undefined`). A bootstrap replicate in which no drawn series has a defined
ratio counts as at or above the bound, i.e. against the hypothesis (`n_rep_undefined`).

**Results that differ between datasets (D26b).** A hypothesis is claimed in general only if
it is supported on all three datasets; supported on one or two, the claim is limited to those
datasets and reported per dataset; on none, it is not supported (`claims` in `decision.json`).

## 2. Descriptive tables (no test)

- `cells.csv`: every configuration of the Stage 3 registry against the full model, per cell
  (two-sided 95 % intervals, series more than 2 % worse than their own first stage), plus
  `F000-sa_main`, the earlier pre-registered rule of Study 1 applied to the published hybrid.
- `comparators.csv`: the full model against LightGBM and XGBoost with the same inputs,
  LightGBM refitted every 91 days (13 weeks on DFF; primary split), the published AR-LRX
  (`F000`), the earlier rule, the published linear and structural first stages alone, ETS
  (not on DFF), seasonal naive, and on the primary split the deep-learning models (N-HiTS,
  TiDE, Chronos-3-mini; LSTM on SPR only), which are also compared with LightGBM. Chronos is
  compared on the rows it covers.
- `secondary.csv`: component B; registered as secondary analysis on `spr_pandemic` (D21e): full
  model against B-linear, B-structural, B-ets, B-nodiscount, B-frozen, LightGBM; adaptive first
  stage alone against the published linear and structural first stages and ETS.
- `factorial.csv`, `gates.csv`, `hypotheses_by_split.csv`.
- **Complementary metrics (D29), in `cells.csv` and `comparators.csv`:** the same comparisons by
  mean absolute error (`mae_geo_*`: geometric mean of the series MAE ratios, i.e. of the series
  MASE, with a two-sided 95 % interval; `mae_panel_*`: ratio of panel MAE) and the bias of every
  forecast (`mean_error` = mean of forecast minus outcome, `rel_bias_pct` = sum of forecast minus
  outcome over the sum of outcomes, %). Secondary and descriptive; no test.

**Seasonal naive on the confirmation data.** DFF: the value 52 weeks earlier. IRPD and SPR:
median of series x day of week on training + validation (no promotion key exists). A missing
value is replaced by the series median, then by the panel median (training + validation).

## 3. Safeguards of the analysis

- Runs only after the tag (guard) and after `tools/s5_21_analysis_check.py` passed on the
  machine with the code now in `src/` and `tools/`.
- Starts only when every tree job and every deep-learning job of the plan exists with the code
  now in `src/`; otherwise exit code 2 and no table. Jobs of other code stop it.
- `decision.json` records the code versions and whether the evaluation code is still that of
  the tag (`analysis_code_as_registered`); a later change is a deviation and is reported.
- Every cell is evaluated once and cached until its job files or the evaluation code change.

## 4. Re-run by a co-author (`tools/s5_90_compare_rerun.py`)

Called by `tools/r1_rerun_confirm.bat` after every session:
1. completeness of all jobs; a session stopped at its time limit gives exit code 2 and
   `completeness.json`, and `r1` asks for another session;
2. the registered analysis on the co-author's machine, copied to `results/rerun_<name>/analysis`
   with run logs, data manifests, check records and dataset records;
3. comparison with the reference results (`--reference`, or `results/confirm/analysis` of
   the public repository). Without them, the corresponding author compares later:
   `python tools/s5_90_compare_rerun.py --rerun results/coauthor_reruns/<name>`.

**Tolerance (D26b).** Reproduced if (a) same fitting, deep-learning and evaluation code and
bootstrap settings, both analyses complete; (b) identical data: dates, rows and series of every
cell, selected series and selection counts; (c) the nine decisions identical; (d) for every
tree-based forecast in every cell (all configurations and tree-based comparator lines), panel
RMSE within 0.5 % relative. Deep-learning lines are reported, not judged.

## 5. Checks (`tools/s5_21_analysis_check.py`, dummy archives and synthetic numbers)

Registered settings and comparators; paired statistic equal to that of Stage 3 when every
ratio is defined (points and replicates); independent recomputation from outcomes; undefined
ratios and empty replicates; limit and p value agree at every order statistic; Holm equal to
statsmodels; decisions on constructed effects (superiority, non-inferiority, incomplete sets);
forecasts follow the confirmation plan; reference lines per dataset and split; seasonal naive;
no change of gates or earlier forecasts when the last test outcomes change; analysis end to
end (all outputs, nine decisions, identical second run); incomplete and mixed job sets; the
re-run tolerance; the guard. Linux test machine: 15 of 15 (`results/confirm/analysis_check_linux.json`).
Since D29 also the complementary metrics recomputed independently from the outcomes: 16 of 16 on the
Linux test machine (run in four parts, the script unchanged; the record says so).
