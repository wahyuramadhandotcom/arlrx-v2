# Stage 5: pseudo-split on the development data (step 6d)

Decision D27. Code: `pseudo6d/p6d_data.py` (pseudo-confirmation data), `pseudo6d/p6d_run.py`
(driver), `pseudo6d/p6d_run.bat` (reference machine), checks `pseudo6d/p6d_check.py`. Output
`results/pseudo6d/`. **Exploratory:** the results come from development data and change no
hypothesis, bound, test or rule fixed in D26b.

## 1. Purpose

1. Show that the registered confirmation chain runs end to end on real data of the expected
   size: the tree runner (`tools/s5_10_confirm_run.py`), the registered analysis with Holm's
   correction and the claim rule (`tools/s5_20_confirm_analyse.py`), and the re-run comparison
   with its completeness check and tolerance (`tools/s5_90_compare_rerun.py`).
2. Estimate the width of the intervals of H1-H3 for the numbers of series expected on the
   confirmation data, for the precision statement of `prereg-v2`.

## 2. What runs and what does not change

The three scripts run unchanged; the driver imports them as modules. Nothing in `src/` or
`tools/` changes, so the code checks of D25a and D26a stay valid (fit code fe66a54f2945,
deep-learning code 52fe5f6f83e0, evaluation code 1ae2581927c7; the driver stops if any differs
or if `src/` or `tools/` is not committed). While the driver runs, and nowhere on disk:

- `arlrx2.confirm.load` returns the pseudo datasets; the scripts are called with `--source`, so
  they never ask the guard to open `data/confirm/`;
- `arlrx2.confirm_deep.MODELS` is empty: no deep-learning comparator in 6d (D27). The hypotheses
  do not use them, the deep-learning code ran on the development data in Stage 3 (D17-D19) and
  its checks passed on the reference machine (D25a);
- inside `s5_90` the call of `s5_20` goes to the analysis of the driver;
- `ARLRX2_FORCE_LOCK=1` for the process and its children, and an audit hook stops the process if
  any file under `data/confirm/` is opened.

## 3. Pseudo-confirmation data

The datasets are built from `data/raw/` with the registered assembler (`confirmdata._assemble`,
unchanged): 70/15/15 split of the period grid, four rolling origins, selection from the training
block (demand > 0 in at least 50 % of the open periods of the last 365 days or 52 weeks; caps
300 and 250 per market; DFF uncapped; permutation seed 20261221), history columns, closure
detection. They carry the names of the confirmation datasets so that every name-dependent rule
runs as on the confirmation data (no ETS on `dff`, origins of 13/26 weeks and the 52-week
seasonal naive on `dff`, closure re-detection and B-noclosure on `irpd` and `spr`, the dated
origin of `spr_pandemic`, Holm over nine tests, claims over three datasets).

| Name | Built from | Series (official run) | Covariates |
|---|---|---|---|
| `dff` | M5, weekly (Thursday to Wednesday, as DFF), store x department totals | 70 | Holiday (`us_holiday_dates`), DealShare, PriceIndex with the formulas of `build_dff`; a deal is a unit price below 95 % of the item's training-block median (M5 has no deal codes); the leakage audit of `build_dff` chooses same week |
| `irpd` | M5, one store (TX_1, first of a permutation with seed 20261221), items, daily; a series starts at its first sale | 300 of 631 qualifying | Holiday (US dates), SNAP days of Texas in the place of Ramadan |
| `spr` | Favorita, two stores of one city (stores 5 and 16, Santo Domingo; rule in `favorita_stores`), items, daily; a day without lines is zero demand | 250 per store | Holiday per store (national, provincial, city), Promo_lag1; no Price_lag1 (Favorita has no prices) |
| `spr_pandemic` | the stores of `spr`, the dated origin of D21e moved back six years: validation from 2013-12-18, test 2014-03-11 to 2014-04-21 | 250 per store | as `spr` |

**Cut.** M5 data end on 2014-10-19, Favorita data on 2016-03-28: the day before the first
validation day of the primary split of Stage 3, read from the stored Stage 3 jobs. Every
validation and test block of Stage 3 (primary split and four origins) starts on or after these
days (checked), so the pseudo data hold only periods that were training data in Stage 3.

**Limits.** `dff` and `irpd` both come from M5 (all stores aggregated; one store at item level),
so the three primary pseudo datasets are not independent. `spr_pandemic` tests the code path of
the dated origin only; the development data have no pandemic level shift. M5 and Favorita are
supermarkets, not pharmacies.

## 4. Steps (`pseudo6d\p6d_run.bat [hours]`, resumable)

1. `build`: the four datasets (cached in `cache_data/`; the Favorita lines of the two stores in
   `results/cache_pseudo6d_lines/`), `datasets/*.json`, `mapping.json`, `README.md`.
2. `trees`: the 249 tree jobs of the registered plan, full grid and seeds (`trees/`).
3. `analyse`: the registered analysis, 2,000 replicates (`analysis/`, as written by `s5_20`).
4. `precision`: for each dataset and hypothesis the distance from the estimate to the one-sided
   95 % limit, the same at the Holm worst case (alpha / 9), and the width of the two-sided 95 %
   interval, decisive analysis (mean of the five splits), for 25, 50, 100, 200, 300 and 500
   series (20 random subsets per size, seed 20261221; the series are not refitted, so a subset
   only approximates a dataset of that size) and for the full set, whose rows must equal
   `analysis/hypotheses.csv` (`precision/`).
5. `rerun-test`: the jobs copied without those of `dff` (`rerun_trees/`); `s5_90` on the
   incomplete copy (expected exit 2); the `dff` jobs refitted in the copy; `s5_90` again with
   `analysis/` as reference (expected exit 0 and the tolerance of D26b met). This measures the
   difference between two fits of the same jobs on one machine (`rerun_test/steps.json`,
   `comparison.md`).

The batch file first runs `pseudo6d/p6d_check.py` unless its record is valid for the committed
code. Expected time on the reference machine: checks 20 to 40 min, Favorita scan 10 to 20 min,
trees about 9 to 12 h (`irpd` 3.5 to 4.5 h, `spr` 4.5 to 6 h, `dff` about 1 h, `spr_pandemic`
about 0.5 h; estimated from the Stage 3 run log), analysis, precision and re-run test 2 to 3 h.

## 5. Checks (`pseudo6d/p6d_check.py`)

locked (guard, registered loader, audit hook), code (hashes, committed `src/` and `tools/`,
before and after), cut (equal to the Stage 3 jobs; every pseudo dataset ends before it; every
Stage 3 validation and test block starts after it), format (layout of the registered builders,
caps, strata, origins, moved dated origin, module constant restored), rules (no ETS job on
`dff`, B-noclosure where closures exist, 249 jobs), determinism (same build twice), end to end
(`p6d_run.py all --quick`: small caps 20 and 10 per store, tiny grid, 200 replicates; all jobs,
nine decisions and the claims, precision rows equal to the analysis, re-run test exit 2 then 0
and REPRODUCED), untouched (no file under `data/confirm/` changed). Linux test machine: 9 of 9
(`results/pseudo6d/p6d_check_linux.json`; the end-to-end check resumed `--quick` steps run
before, because that machine stops long processes). The reference machine runs them from
scratch; the driver accepts only such a record.
