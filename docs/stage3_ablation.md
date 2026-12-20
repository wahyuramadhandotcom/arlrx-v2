# Stage 3: development runs and ablation

Date: 2026-12-17, results 2026-12-19. Decisions D10, D12, D15 and D16. Everything here is
**exploratory** (development data). No confirmation file is read. Sections 1 to 6 describe the
procedure, fixed before the results; section 7 summarises the results.

## 1. What is run

- **Cells:** five panels (M5, Favorita, Rossmann, PharmaSales daily and weekly) x five splits
  (published 70/15/15 split, four rolling origins) = 25 cells.

| Panel | Test block of an origin | Validation before it |
|---|---|---|
| M5, Favorita, Rossmann | 42 days | 84 days |
| PharmaSales daily | 90 days | 180 days |
| PharmaSales weekly | 13 weeks | 26 weeks |

- **Configurations:** the 26 of `src/arlrx2/ablation.py` (21 one-factor rows, 2 x 2 x 2 factorial).
  They need 16 second-stage trainings; the one-seed row reads the first seed of the five-seed job,
  so 15 are fitted. Two comparators are added: XGBoost with the same inputs, and LightGBM
  refitted every 91 days (primary split).
- **Jobs:** 385 (pharma_weekly 76, pharma_daily 76, m5 81, rossmann 71, favorita 81). One job = one
  training at one cell: choice among four grid configurations, validation forecasts of five seeds
  for the gate, refit on training + validation, test forecasts of five seeds.
- **Not run:** ETS on Rossmann (no rows for closed days). `B-noclosure` equals the full model where
  the data hold no closed days (Rossmann, PharmaSales) and shares its job there.

## 2. How to run (reference machine)

```
git add, commit                           src/ and tools/ must be committed
tools\s3_run_ablation.bat                 everything, can be stopped and started again
tools\s3_run_ablation.bat 10              at most about 10 hours of fitting in this session
.venv\Scripts\python.exe tools\s3_10_ablation_run.py --plan        what is left
.venv\Scripts\python.exe tools\s3_20_ablation_analyse.py           tables for the finished cells
```

The fitting script refuses to write official results if the code checks have not passed on the
same machine with the same fitting code, if `src/` or `tools/` is not committed, or if stored jobs
come from another version of the fitting code. It prints no accuracy.

**Runtime:** about 25 to 40 hours in total. This is an estimate from the Stage 2 pilots (one fit with
900 trees and 127 leaves: about 20 s on M5, 35 s on Rossmann, 65 s on Favorita), not a measurement.
Roughly half of it is Favorita.

## 3. Reading the results

| File in `results/stage3/ablation/` | Content |
|---|---|
| `report.md` | all tables |
| `cells.csv` | each configuration in each cell against the full model, with intervals |
| `scores.csv`, `freeze.json` | freezing rule and decision |
| `factorial.csv` | main effects and interactions of A, B, C |
| `comparators.csv` | full model against the reference lines |
| `gates.csv` | chosen weights |
| `run_log.csv`, `jobs_manifest.csv` | commit, runtime, SHA-256 of every job |

Both accuracy measures are always shown: panel RMSE (dominated by large series) and the geometric
mean of the per-series RMSSE ratio (the typical series). The freezing rule uses the second.

## 4. Freezing rule (D10, made precise in D15)

1. Score = mean log RMSSE ratio against the full model: over series, over the five splits, over
   PharmaSales daily and weekly, over the four datasets.
2. A configuration replaces the full model only if exp(score) <= 0.995 **and** its mean ratio is at
   most 1.005 on each dataset. Among several, the best score counts. Changes are not combined.
3. The online gate must in addition not raise the number of series more than 2 % worse than
   their first stage, on PharmaSales or on Favorita (sum over the five splits).

`S-direct` (LightGBM alone) and `S-stage1only` are eligible too. If one of them were chosen, the
method would have lost on the development data, and that would be reported.

## 5. Points a reviewer will raise, and where the answer will be

| Question | Where |
|---|---|
| Is the gain of B a method or data cleaning? | `B-noclosure`, `B-nodiscount`, `B-frozen`, and LightGBM with the same closure rules |
| Why a residual model and not stage one as a feature? | `S-feature` against `full`, all datasets |
| Does the gate help at all? | `A-ungated`, `A-scalar`, `A-panel`; harmed series |
| Is the comparator handicapped because it is not updated in test time? | LightGBM refitted every 91 days |
| Do the components need each other? | factorial, interactions AB, AC, BC |

## 6. Limits

- The development test blocks were already used in Stage 2, so these results describe the design
  and do not confirm it.
- In the factorial, factor C changes learner, features and the extra stage-one feature together.
  The one-factor rows separate them.
- PharmaSales has no published structural first stage; `B-structural` there is the mean per product
  and day of week (weekly: per product).
- The published AR-LRX on PharmaSales drops the first lags before splitting, so its primary test
  block starts a few periods later; the comparison uses the rows both cover (over 99 %).

## 7. Results (D16)

Run on the reference machine: 385 of 385 jobs, commit d816545, 34.2 h. All numbers:
`results/stage3/ablation/report.md`. **Decision: the full model stays** (no alternative meets rule 2).

Full model against LightGBM with the same inputs (geometric mean of series RMSE, %):

| Dataset | Primary split | Mean of four origins | Splits with interval below 0 |
|---|---|---|---|
| Favorita | -3.6 | -3.7 | 5 of 5 |
| M5 | -4.5 | -3.0 | 3 of 5 |
| Rossmann | -0.9 | -2.8 | 1 of 5 |
| PharmaSales daily | -2.2 | -1.4 | 1 of 5 |
| PharmaSales weekly | -2.7 | -2.4 | 0 of 5 |

Factorial (published AR-LRX to the full model), geometric mean, mean over five splits: B is the largest
and clearest effect (-3 to -9 %, except weekly PharmaSales); C helps on all but weekly PharmaSales
(-1.7 to -10 %); A is about 0 (Favorita -1.0 %); B and C overlap (interaction +0.9 to +5.0 %).

What this means for the claims:
- B is the main contribution, and it is not only data cleaning: LightGBM gets the same closure rules
  and loses.
- The gate matches the per-series scalar gate in accuracy, and protects against the ungated model
  (PharmaSales 7 against 32 harmed series), but harms **more** series than the scalar gate on Favorita
  (427 against 340). It cannot be sold as better protection than the scalar gate.
- On Rossmann the lead over LightGBM is small and clear at one origin only. Weekly PharmaSales
  (8 series) cannot separate the models.
- The Stage 2 PharmaSales leads over LightGBM (-4.1 % and -5.6 %) were too large: that LightGBM had a
  fixed 900 trees; with the grid the leads are -2.0 % and -1.6 % (panel RMSE, primary split).

## 8. Deep-learning comparators (D17)

Run after the freeze, on the primary split, as comparators only (they cannot change the design).

```
git add, commit                           src/ and tools/ must be committed
tools\s3_run_dl.bat                       checks, fitting (.venv-dl), analysis (.venv); resumable
tools\s3_run_dl.bat 10                    at most about 10 hours in this session
```

| Model | Inputs | Choice | Final |
|---|---|---|---|
| N-HiTS, TiDE | target, known covariates, calendar; closed days masked in the loss; per-window scaling robust (TiDE) or none (N-HiTS, D18) | 2 input lengths x 2 sizes, validation RMSE, seed 42, early stopping | refit on training + validation, five seeds, averaged |
| Chronos-3-mini | context 256, known covariates, `cross_learning=False` | none (zero-shot) | mean forecast; 200 sampled series on Favorita and Rossmann |

Output in `results/stage3/deep/`: `report.md`, `comparators.csv` (full model and LightGBM with the same inputs
against each deep model, on the rows both cover), `selection.csv`, `run_log.csv`. Expected runtime about
25 to 30 h (estimate).

**Correction (D18).** The first N-HiTS run did not learn (step 0 chosen, divergence on windows with
few open days). It was corrected and run again; TiDE and Chronos stand. The failed run is kept in
`results/stage3/deep/failed_nhits_D18/`.

**Results (D19).** Full model against each deep comparator, geometric mean of series RMSE, %
(negative: full model more accurate; * interval includes 0):

| Comparator | PS weekly | PS daily | M5 | Rossmann | Favorita |
|---|---|---|---|---|---|
| TiDE | -7.3 | -2.7 | -14.4 | -50.4 | -11.7 |
| N-HiTS | -16.6 | -1.8 | -10.3 | -5.0* | -15.4 |
| Chronos-3-mini, zero-shot (Rossmann, Favorita: 200 series) | +4.6* | -3.0 | -8.9 | -7.8* | -4.4 |

The deep models are also weaker than LightGBM with the same inputs on the three retail panels. TiDE's
weakness on Rossmann was already visible on the validation block (`diagnosis_val_test.csv`), so it is
not a failed fit. Chronos is the only model ahead of the full model on any panel (weekly PharmaSales,
not significant); this matters for the weekly confirmation data (DFF).
