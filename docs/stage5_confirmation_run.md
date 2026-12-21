# Stage 5: the confirmation run (step 6b)

Decision D25. Code: `src/arlrx2/confirm.py`, `src/arlrx2/confirm_deep.py`,
`tools/s5_10_confirm_run.py` (trees), `tools/s5_30_dl_run.py` (deep learning), driver
`tools/s5_run_confirm.py`, started by `tools/s5_run_confirm.bat`. Checks on dummy archives:
`tools/s5_00_confirm_check.py` (main environment), `tools/s5_31_dl_check.py` (`.venv-dl`).
The analysis of the hypotheses and the comparison of a re-run (step 6c, D26): `docs/stage5_analysis.md`.

## 1. How to run (reference machine, after `prereg-v2`)

```
tools\s5_run_confirm.bat 10        at most about 10 hours in this session; start again to continue
```

The driver stops at once while the data are locked (tag `prereg-v2` missing, or `src/` or
`tools/` not committed). Otherwise it
1. checks the SHA-256 of every confirmation file (`results/confirm/manifest_check_*.csv`);
2. runs the code checks of the builders and of the tree runner if they are not yet valid for
   this code on this machine (`results/stage4/confirmdata_check_windows.json`,
   `results/confirm/confirm_check_windows.json`);
3. fits the tree jobs (`results/confirm/trees/`);
4. runs the deep-learning checks if needed (`results/confirm/dl_check_windows.json`) and the
   deep-learning comparators (`results/confirm/deep/`);
5. runs the analysis checks if needed (`results/confirm/analysis_check_windows.json`) and the
   registered analysis (`results/confirm/analysis/`, D26).
A stopped run loses at most the running job. Jobs of another code version stop the run, so
results of two code versions are never mixed. No accuracy is printed at any step.

## 2. Cells

| Dataset | Splits | Origins (test / validation) | Closed periods |
|---|---|---|---|
| DFF | primary + four rolling origins | 13 / 26 weeks | none detected |
| IRPD | primary + four rolling origins | 42 / 84 days | re-detected per split |
| SPR | primary + four rolling origins | 42 / 84 days | re-detected per split |
| SPR pandemic (`spr_pandemic`) | its own primary split only (D21e) | 42 / 84 days | re-detected |

The definition of a rolling origin and of closure re-detection is that of `splits.py`, which
stays unchanged because it is part of the code hash of the stored Stage 3 jobs. On the primary
split the confirmation cell equals the cell of `splits.make_cell` exactly (checked).

## 3. Jobs

**Trees** (`tools/s5_10_confirm_run.py`): every second-stage training of the frozen Stage 3
registry (21 one-factor rows and the 2 x 2 x 2 factorial, which share 16 trainings), XGBoost
with the same inputs, and LightGBM refitted every 91 days (DFF: 13 weeks) on the primary
split. The job code is `ablation_fit.run_job`, unchanged. Two dataset-specific rules:
- the row "B-noclosure" is fitted where closures exist (IRPD, SPR); on DFF it equals the full
  model, as on the Stage 3 datasets without closures;
- **the ETS first stage is not used on DFF**: ETS needs regularly spaced series, and DFF
  series can have weeks without a record (flagged weeks, temporary store closures). This is
  the rule of Stage 3 for Rossmann (D15b). Rows B-ets and the ETS reference line are therefore
  absent for DFF.

Number of jobs: DFF 71, SPR pandemic 16, IRPD 81, SPR 81; 249 in total. Every evaluation row
(gates, the published AR-LRX = factorial cell F000 with the panel gate, the earlier
pre-registered rule, stage one alone) is computed from these jobs without further fitting.

**Deep learning** (`tools/s5_30_dl_run.py`, primary split only, procedure of D17 and D18
unchanged): N-HiTS, TiDE and Chronos-3-mini on DFF, IRPD and SPR; **LSTM on SPR only** (D9),
with the same treatment as N-HiTS and TiDE (grid 28 or 56 days x 64 or 128 units, two layers,
no per-window scaling, as N-HiTS after D18). No deep model on the pandemic origin (secondary
analysis of component B only). Chronos uses all series where the test block has at most
50,000 windows and a fixed sample of 200 series otherwise (expected: SPR sampled).

## 4. Expected runtime on the reference machine (estimate)

From the Stage 3 run log, scaled by the number of rows (Favorita about 3 million rows took
24 h for all its jobs): trees about 12 to 15 h if the caps of D24 are filled (SPR 500 series,
IRPD 300), most of it SPR. Deep learning about 25 to 30 h (TiDE and N-HiTS 2 to 3 h each per
dataset, LSTM 3.5 to 3.7 h, Chronos up to 6 h on the SPR sample). In total about 40 to 45 h,
split over several sessions. The true number of series is known only when the data are
opened, so the estimate is reported again in the run log.

## 5. Checks (dummy archives, before the registration)

- `tools/s5_00_confirm_check.py`: origins and closure re-detection per split; the primary
  cell equals that of Stage 3; every cell partitions its rows; the job plan; every job runs on
  three cells and returns finite forecasts; the same job twice gives identical forecasts, and
  changing the outcomes of the last test period changes no choice and no earlier forecast; the
  runner resumes without refitting and stops with exit code 2 at the time limit; the runner
  refuses the real data while they are locked.
- `tools/s5_31_dl_check.py`: the checks of `tools/s3_31_dl_check.py` repeated at this commit;
  the input rules of D17 on cells of the three confirmation datasets; LSTM: no look-ahead,
  same seed same forecast, configuration choice independent of test outcomes, no scaling, runs
  on an SPR cell; the deep runner resumes, stops at the time limit and refuses locked data.
- The guard has a switch that can only lock (`ARLRX2_FORCE_LOCK`), so that the checks can
  test the refusal also after the registration.
- The driver was run end to end on a throw-away copy of the repository with dummy archives
  in `data/confirm/`, their own manifests and a `prereg-v2` tag: manifests, checks, tree jobs
  and the stop at the time limit behaved as intended.
