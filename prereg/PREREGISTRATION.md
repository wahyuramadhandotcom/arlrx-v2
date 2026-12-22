# Pre-registration v2 (Study 2)

**Status: REGISTERED.** This document is frozen at the git tag `prereg-v2` of this repository
and archived with the release of that tag on Zenodo. The DOI of the archive is listed in
`README.md` and in `docs/decision_log.md` (a document cannot hold the DOI of its own archive).
Registration took place before any confirmation dataset (DFF, IRPD, SPR) was opened; the code
refuses to read them on a commit that does not contain the tag (`src/arlrx2/guard.py`). This file
is not edited after registration; any later change to the study is a deviation and is reported
as section 10 prescribes.

**Working title.** Adaptive first stages for residual hybrid demand forecasting: evidence
from new pharmaceutical and retail data.

**Authors.** Wahyu Ramadhan (corresponding; Department of Information Technology, Universitas
Islam Negeri Mataram; ORCID 0000-0002-9764-6128), Haeruddin (Department of Information
Technology, Faculty of Computer Science, Universitas Internasional Batam; 0000-0003-0377-2244),
Idham (Department of Information Systems and Technology, Universitas Muhammadiyah Mataram;
0009-0007-4751-2045), Jamaluddin (Department of Informatics Education, Universitas Hamzanwadi;
0000-0001-9826-2591), Sayidina Ahmadal Qososyi (Data and Research Division, Bimajaya, Mataram;
0009-0009-4276-3034). Contact: wahyu@uinmataram.ac.id.

**Code.** github.com/wahyuramadhandotcom/arlrx-v2 (this repository). The development builders
import the earlier study at its tag `results-v1` (github.com/wahyuramadhandotcom/signal-aware-gating)
and the published AR-LRX code at tag `v1.0-dissertation-code`
(github.com/wahyuramadhandotcom/arlrx-code). The code that produces and analyses the
confirmation runs is fixed by three hashes, recorded by every job and every analysis: fitting
**fe66a54f2945**, deep learning **52fe5f6f83e0**, evaluation **83807969a46d**.

**Form.** The study analyses existing data, so this document follows the questions of the
template for secondary data analysis of van den Akker et al. (2021), Meta-Psychology 5,
doi:10.15626/MP.2020.2625, in particular what the authors knew about the data before
registering (section 2). Every decision since 14 December 2026 is in `docs/decision_log.md`
(D1 to D29b at the time of writing), with its date, its basis and the data seen at that time.

---

## 1. Research question and hypotheses

Two-stage hybrid models, in which a simple model forecasts the level of a demand series and a
machine-learning model corrects its errors, remain common in pharmaceutical and retail demand
forecasting. A single gradient-boosted model trained on all series at once is now a strong
default, and it is not clear when the correction step of a hybrid still adds accuracy. This
paper reports two studies of that question (D20).

**Study 1** (registered as `prereg-v1`, doi:10.5281/zenodo.25109070; results `results-v1`,
doi:10.5281/zenodo.25171726) asked whether validation data can tell, series by series, if the
correction will help on new data. Its main rule, which applied the correction only when the
validation residual showed a reliable signal, was not supported on M5 and Favorita: a plain
per-series weight chosen on validation data did as well, and withholding the correction cost
more accuracy than it saved. Study 1 is reported exactly as registered.

**Study 2** (this registration) asks what must change in the hybrid for its advantage over a
global model given the same inputs to hold on data that played no part in its design. Its
design was built openly from the result of Study 1 (D3 to D16): the first stage adapts to
shifts in level by combining fits over several lengths of history (component B), the
correction is shrunk towards a panel-wide weight when the evidence for it is weak (component
A), and the correction is a LightGBM model that also receives the first-stage forecast
(component C). The development evidence made B the main contribution and A a safeguard only
(D16).

**Primary hypotheses.** Three, each tested on each of the three confirmation datasets (DFF,
IRPD, SPR; section 3), nine tests in all. "Full model" is the frozen design of D12 and D16.

| | Hypothesis | Comparison: full model against | Bound |
|---|---|---|---|
| **H1** | The full model is more accurate than LightGBM given the same inputs | LightGBM alone with the same features, closure rules, grid and seeds (`S-direct`) | 0 |
| **H2** | The adaptive first stage makes the hybrid more accurate than the published linear first stage | the full model with the published linear first stage, all else equal (`B-linear`) | 0 |
| **H3** | The evidence-weighted gate is not less accurate than the per-series scalar gate by more than 0.5 % | the full model with the per-series scalar gate (`A-scalar`) | log(1.005) |

A hypothesis is supported on a dataset if the statistic lies below its bound with a
Holm-adjusted one-sided p value of at most 0.05; the statistic, the test and the decision rule
are in section 6. H1 is the bar a reader of a
forecasting journal will ask for; the published AR-LRX is too weak a comparator (D16). H2
isolates component B: only the first stage differs. H3 is a non-inferiority test, because the
development data showed no accuracy gain of the gate over the scalar gate (D16); the gate is
not claimed to protect better than the scalar gate, since on Favorita it harmed more series.

Two choices a reader may question are fixed here with their reasons. *The comparator of H1 is
not re-estimated during the test block, whereas the first stage of the full model is.*
LightGBM with the same inputs receives the same history features, recomputed every period from
outcomes up to t - 1, so it uses new information as it arrives; it only keeps its fitted
parameters. LightGBM refitted every 91 days (13 weeks on DFF) is registered as a secondary line;
on the development data and on the pseudo-split, refitting did not make LightGBM more accurate
(D16, D27a). A LightGBM with time-decay sample weights was not part of the development and is
not added. *Component A stays in the full model although it did not beat the scalar gate.* The
freezing rule fixed before the ablation (D10, D15) replaced a component only if an alternative
was better by at least 0.5 % on average and not worse by more than 0.5 % on any dataset; the
scalar gate did not meet it. The gate is meant to be stable rather than more accurate: with few
validation blocks or few series it falls back towards the panel weight or the first stage
instead of fitting a weight per series from little evidence. H3 tests only that this costs no
more than 0.5 %.

## 2. What the authors knew before registering

**Development data.** PharmaSales, Rossmann, M5 and Favorita were used freely to design and
freeze the method (Stages 2 and 3, D3 to D19; summary in `docs/stage3_ablation.md`). M5 and
Favorita were the confirmation data of Study 1 and are development data only here (D1). On
the development data the full model was more accurate than LightGBM with the same inputs on
all five panels (geometric mean of series RMSE, primary split: Favorita -3.6 %, M5 -4.5 %,
Rossmann -0.9 %, PharmaSales daily -2.2 %, weekly -2.7 %), but the interval excluded zero on
few splits outside Favorita and M5; component B was the largest effect and A was close to zero.

**Pseudo-split on development data (D27, D27a).** Before registration the whole confirmation
chain (tree runner, this analysis with Holm's correction and the claim rule, the re-run
comparison) was run on pseudo-confirmation datasets built from the development data with the
registered builders, cut before the first validation day of Stage 3. Its results are known to
the authors and are reported here so that readers can judge them: H1 was supported on the
daily Favorita item panel only (estimates: weekly M5 +0.4 %, daily M5 items -0.5 %, Favorita
items -1.6 %); H2 on the two daily panels (weekly M5 +2.9 %, against the hypothesis); H3 on
all three. **No hypothesis, comparator, bound, test, decision rule or data rule was changed
after these results** (D27 h). The weekly result is a known risk for H2 on DFF.

**Confirmation data.** Chosen from licences and descriptions only (D2), downloaded and hashed
without opening (D2a), and kept locked by code. What was read is listed with file hashes in
D2, D2a and D24: the dataset pages and licences; the DFF data manual (movement file, download
table, week calendar, Analgesics page); the SPR `README.txt`, which shows a three-row example
from May and June 2019; inside the IRPD archive, `README.md` and the processing script
`generate_processed.py`; and the names and sizes of the archive members. No data file was
unpacked, parsed, summarised or plotted. The IRPD folder `EDA Notebook/` was never opened and
will not be opened. Facts about the confirmation periods learnt from this documentation: IRPD
has no records on 1 January of each year, on Eid al-Fitr (22 April 2023, 10 April 2024,
31 March 2025) and on 9 and 10 October 2025 (pharmacy closed), and stock-take spikes in July
2023 and on 14 August 2025; the SPR archive folders are named `Market 1/`; the DFF manual's
event column differs from the calendar in 10 of 62 event weeks. The first author confirmed
that he had not used or opened any of the three datasets before (D2a); the four co-authors,
who joined later, confirmed the same to him on 22 December 2026 (D28).

**Literature.** arXiv 2610.25170 compares models on Dominick's categories including
analgesics; only its summary was read (no analgesics figure), and its full text is not read
before the tag (D11). Perin et al. (2025, doi:10.5220/0013649800003967) published LR, LSTM and
GRU results on SPR; it was read, including its accuracy figures, when the LSTM comparator was
chosen (D9). Those figures describe other models on 250 SPR products and were not used in the
design; no SPR value beyond the README example was seen. Chronos-3 training sources were checked (D21; table
in section 5).

**Review of this draft.** A review of the draft, assessed by the first author on 22 December
2026, led to the complementary metrics of section 8, the note on anonymised
copies in section 11 and the explanations in sections 1, 4 and 7 (D29, D29c). It changed no
hypothesis, bound, test or rule.

## 3. Data

| | DFF | IRPD | SPR |
|---|---|---|---|
| Dataset | Dominick's Finer Foods, category Analgesics (Kilts Center, University of Chicago) | Indonesian Retail Pharmacy Sales and Stock Transaction Dataset 2023-2025, version 3 (doi:10.17632/w6zjtdjk9m.3) | Aggregated daily sales of two medium-sized supermarkets in western Parana, Brazil, 2019-2024, version 1 (doi:10.17632/48xv8626yv.1) |
| Licence | academic research only; Kilts Center acknowledged | CC BY 4.0 | CC BY 4.0 |
| Pinned by | SHA-256 of the first download, re-downloaded independently (D2a) | SHA-256 published by Mendeley | SHA-256 published by Mendeley |
| Frequency | weekly | daily | daily |
| Series | store (sum of unit movement over UPCs) | drug code x selling unit (units never added) | market x barcode |
| Covariates (known before the period) | US holiday week (calendar dates), deal share, price index | national holidays and collective leave, Ramadan | holiday per market, promotion and price of the previous day |
| Cap on series | none | 300 | 250 per market |

Full rules: `docs/stage4_confirmation_data.md` and `src/arlrx2/confirmdata.py` (D24). In short:

- Demand on the log1p scale; a series starts at its first record (DFF) or first sale (IRPD,
  SPR); a DFF store-week with any record flagged `OK != 1` is no record; IRPD days without any
  sales line are kept as zero demand so that the closure rule finds them.
- Same-day values that exist only when something sold never enter: SPR promotion and price
  enter lagged one day, IRPD price, discount and stock do not enter, and the DFF covariates
  enter lagged one week if fewer than 1 % of training rows with a price have zero movement
  (an audit in code, run on the training block).
- **Selection, from the training block only** (fixed before the pseudo-split, D27 g): a series
  qualifies if it has demand above zero in at least 50 % of the open periods of the last 365
  days (52 weeks) of the training block; qualifying series are taken in the order of one fixed
  random permutation (seed 20261221) up to the cap. The number of series is known only when the
  data are built; it is recorded in the run and reported. There is no minimum number of
  series; the precision of a small dataset is reported (section 7).
- After the tag only mechanical repairs of the builders are allowed (file or member names,
  encodings, column names, date formats), each recorded as a deviation. Selection rule,
  window, threshold, caps, seed, covariates and audit threshold may not change.
- If a dataset cannot be built at all, or IRPD version 3 is withdrawn before the run, that
  dataset is dropped and reported, not replaced. The registered tests are then run on the k
  remaining datasets with Holm's correction over their 3 x k tests, no general claim is made
  (section 6), and this is reported as a deviation at the top of the results (D28). The
  registered code needs all three datasets, so applying this rule is itself a recorded
  deviation.
- Confirmation files are never committed or archived; each author downloads them
  (`tools/s1_fetch_confirm.py`; DFF from the Kilts Center).

## 4. Splits and forecasting task

- **Primary split:** 70/15/15 of the period grid (training, validation, test).
- **Four rolling origins:** test blocks of 13 weeks (DFF) or 42 days (IRPD, SPR), each with
  the 26 weeks or 84 days before it as validation and all earlier periods as training; origin
  k ends k test blocks before the last period (definition of D15, `splits.py`).
- **SPR pandemic origin** (secondary analysis of component B, D21e): validation 2019-12-18 to
  2020-03-10, test 2020-03-11 (WHO declaration) to 2020-04-21, later periods dropped; about
  eleven months of training. Fixed from outside the data.
- Closed days (IRPD, SPR) are detected again with the training block of each split: a
  store-day with sales below 5 % of its median training day; a date closed in every earlier
  year on record is forecast as 0. DFF has no closure detection.
- One-step-ahead forecasts (horizon 1), rolled over the test block with inputs up to t - 1.
  This matches daily or weekly replenishment with a short review period. Longer horizons and
  probabilistic forecasts (quantiles) are not analysed; this is a limitation of the study.
- Every model works on the log1p scale (the trained models are fitted on it, Chronos-3-mini
  receives its context on it, ETS and seasonal naive are computed on it) and its forecast is
  returned with expm1, without a bias correction (no smearing), for all models alike, as in
  Stage 3. On the original scale such
  a forecast lies nearer the conditional median than the conditional mean, which RMSE would
  reward, so absolute RMSE levels are not the lowest attainable; the comparisons are like for
  like. No correction is added after the tag.

## 5. Models

**Full model** (frozen in D16; code `src/arlrx2/stage1.py`, `gate.py`, `stage2.py`):

- *First stage (B).* Ridge regression per series (penalty 1) with intercept, day of week
  (daily data), the covariates known in advance, day of week x holiday (IRPD, SPR) and the
  closure-aware history features; re-estimated every period with exponential discounting at half-lives of infinity,
  364, 182, 91 and 56 days (infinity, 52, 26, 13, 8 weeks). The half-lives are combined with
  weights exp(-n/2 (MSE/MSE_min - 1)) from the series' own past one-step errors (discount
  half-life 182 days, 26 weeks). Closed days never update the model. Every first-stage forecast
  uses outcomes up to t - 1, also in the training block.
- *Correction (C).* LightGBM on the first-stage residual, with the first-stage forecast as an
  extra feature ("aug"), the published features plus eight closure-aware history features;
  grid of 300 or 900 trees x 31 or 127 leaves, learning rate 0.05, chosen on validation;
  average of five seeds (42, 1, 2, 3, 4).
- *Gate (A).* Per series the weight w in [0, 1] (step 0.01) that minimises the validation loss
  plus a penalty towards a panel weight, with the per-series least-squares weight shrunk to the
  panel mean by a random-effects model (Paule-Mandel); limits: the per-series scalar gate and
  one panel weight (`docs/stage2_design.md`, section 2.2). Forecast = first stage + w x
  correction, clipped at 0.

**Configurations and comparators**, all on the same test rows:

- the 26 configurations of the ablation registry (21 one-factor rows from the full model and
  the 2 x 2 x 2 factorial from the published AR-LRX to the full model), sharing 16 trainings;
  the rows `S-direct`, `B-linear` and `A-scalar` are the comparators of H1 to H3;
- XGBoost with the same inputs; LightGBM with the same inputs refitted every 91 days (13 weeks
  on DFF, primary split); the published AR-LRX (factorial cell F000, panel gate); the rule of
  Study 1 applied to the published hybrid (`F000-sa_main`); the published linear and structural
  first stages alone; ETS (not on DFF, whose series can have weeks without a record); seasonal
  naive (DFF: the value 52 weeks earlier; IRPD, SPR: median of series x day of week on training
  and validation);
- deep learning, primary split only, procedure of D17 and D18: N-HiTS and TiDE (covariates and
  calendar, closed days masked in the loss, grid of two input lengths x two sizes chosen on
  validation, refit with five seeds), Chronos-3-mini zero-shot (context 256,
  `cross_learning=False`, all series if the test block has at most 50,000 windows, otherwise a
  fixed sample of 200 series), and LSTM on SPR only (the comparator of Perin et al., 2025; same
  treatment as N-HiTS). None on the pandemic origin.

**Chronos contamination** (D21). Training cut-off 15 January 2025.

| Dataset | Status | Consequence |
|---|---|---|
| DFF | possibly seen: not a named training source, but part of the developer's `chronos_datasets` collection | a lead of the full model over Chronos is conservative; a lead of Chronos is not attributed to the method |
| IRPD, SPR | published after the cut-off | none |
| M5, Favorita (development) | in GiftEvalPretrain, a named training source | the development comparisons with Chronos may favour Chronos |

No direction is predicted for the comparison with Chronos on weekly data (DFF): on weekly
PharmaSales Chronos was ahead of the full model (interval including 0, D19). The difference is
reported as an estimate with its interval.

## 6. Statistic, inference and decision rules

Code `src/arlrx2/confirm_eval.py`, `tools/s5_20_confirm_analyse.py` (D26, D26b).

- **Outcome of a forecast:** original scale, clipped at 0, planned closures set to 0, all test
  rows of the cell (the rules of Stage 3).
- **Statistic in one cell** (dataset x split): the mean over series of log(RMSE full / RMSE
  comparator) on the test rows, i.e. the log ratio of the geometric means of the series RMSSE
  (the scale of a series cancels). Negative = full model more accurate. A series with zero error
  under one of the two forecasts has no defined ratio; it is left out of that comparison on both
  sides and counted.
- **Decisive value of a dataset:** the mean of the cell statistics over the primary split and
  the four rolling origins. Sensitivity analysis: the primary split alone.
- **Inference:** two-way bootstrap over series and blocks (7 days; 4 weeks for DFF), 2,000
  replicates, seed 20261221; series weights depend only on the number of series and the seed,
  so the five splits of a dataset share them and a series is one unit. One-sided p value = share
  of replicates at or above the bound; a replicate without any defined ratio counts as at or
  above the bound.
- **Multiplicity and decision:** Holm's step-down procedure over the nine tests at alpha = 0.05.
  A hypothesis is supported on a dataset if its Holm-adjusted p value is at most 0.05. Without
  the correction this equals the one-sided 95 % limit lying below the bound; tables show the
  limit, the p value and the adjusted p value.
- **Claims across datasets** (D26b g): a hypothesis is claimed in general only if it is supported
  on all three datasets; supported on one or two, the claim is limited to those datasets and
  reported per dataset; on none, it is not supported.
- Every hypothesis is reported whatever its outcome, with its estimate and two-sided 95 %
  interval.

## 7. Precision

Estimated on the pseudo-split (D27a): the distance from the estimate to the one-sided 95 %
limit, in percentage points, at the size of the pseudo datasets; in brackets the same at the
Holm worst case (alpha / 9).

| Pseudo dataset (development data) | H1 | H2 | H3 |
|---|---|---|---|
| weekly, 70 series (stands for DFF) | 1.9 (3.2) | 2.2 (3.9) | 0.32 (0.53) |
| daily, 300 series (stands for IRPD) | 0.63 (0.91) | 0.59 (0.86) | 0.05 (0.09) |
| daily, 500 series (stands for SPR) | 0.45 (0.67) | 0.55 (0.78) | 0.06 (0.10) |

Values for 25 to 300 series are in `results/pseudo6d/precision/`. Consequences stated now: on
DFF (about 100 weekly store series) only effects of roughly 2 to 4 % on H1 and H2 can be
resolved, and for H3 the worst-case distance (0.53) exceeds the 0.5 % margin, so H3 can be
supported on DFF only if its estimate is at or below about zero; on IRPD and SPR,
effects below 1 % can be resolved if their series counts are near the caps. A hypothesis not
supported on DFF is therefore weak evidence against it. If a dataset yields far fewer series,
its precision is reported from the same procedure.

## 8. Secondary and exploratory analyses

Registered secondary analyses (reported with two-sided 95 % intervals from the same bootstrap,
no multiplicity correction, no confirmatory claim):

- **Component B under a real level shift** (SPR pandemic origin): full model against
  `B-linear`, `B-structural`, `B-ets`, `B-nodiscount`, `B-frozen` and LightGBM with the same
  inputs; the adaptive first stage alone against the published linear and structural first
  stages and ETS.
- **Comparators:** every line of section 5 against the full model, per cell; the deep-learning
  models also against LightGBM with the same inputs; Chronos on the rows it covers.
- **Factorial effects** of A, B and C and their interactions; the weights chosen by every gate;
  the number of series more than 2 % worse than their own first stage.
- **Weighting by volume:** every comparison above is also reported as the ratio of panel RMSE,
  which is dominated by high-volume series, next to the equal-weight statistic of the tests.
- **Complementary metrics** (D29): every comparison above also by mean absolute error, as the
  geometric mean of the series MAE ratios (equal to the ratio of the geometric means of the
  series MASE, since the scale of a series cancels; a series with zero error under one forecast
  is left out on both sides and counted, as in section 6) with its interval, and as the ratio of
  panel MAE; and the bias of every forecast, as mean error (forecast minus outcome) and relative bias
  (sum of forecast minus outcome over the sum of outcomes). Same outcome rules as the tests.
- **Computing time:** the fitting time of every job, from the run logs (minutes per model, dataset
  and split, on the reference machine).

Anything else, including any analysis suggested by the results, is labelled exploratory.

## 9. Execution and safeguards

- Runs on the reference machine (Windows 10, Python 3.10.11, packages of `requirements.txt` and,
  for deep learning, `requirements-dl.txt`) with `tools/s5_run_confirm.bat`, resumable. The
  driver refuses to start while the tag `prereg-v2` is missing from HEAD or `src/` or `tools/`
  has uncommitted changes; it then checks the SHA-256 of every confirmation file, repeats the
  code checks if they are not valid for this code on this machine, fits the 249 tree jobs and
  the deep-learning comparators, and runs this analysis after the last job. Jobs of another
  code version stop the run; no accuracy is printed during the run.
- Every job records its code hash, commit and environment, is written once, and is listed with
  its SHA-256 in `jobs_manifest.csv`; `decision.json` records whether the evaluation code is
  still that of the tag.
- Code checks passed on the reference machine before registration, all at the code of commit
  d1cc993: builders 16 of 16, tree runner 9 of 9, deep learning 37 of 37 including Chronos with
  its weights (D29b), and the analysis with the complementary metrics of D29, 16 of 16 (D29a).
  The complete chain ran on the pseudo-split with 9 of 9 checks and all 249 jobs (D27a).
- Expected compute: tree jobs about 12 to 15 h (12.8 h for the pseudo-split, D27a); deep
  learning about 25 to 30 h (D25).
- **Re-run** (optional, D23): a co-author may repeat the run on his own computer from the tag
  with data he downloaded himself (`docs/rerun_guide.md`). It reproduces the results if code and
  settings are the same, the data identical (dates, rows, selected series), the nine decisions
  identical, and the panel RMSE of every tree-based forecast in every cell within 0.5 %;
  deep-learning lines are reported only (D26b f). A re-run by the first author is not called
  independent.

## 10. Failures and deviations

- A job that fails is run again with the same settings; its failure is logged.
- A deep-learning comparator that cannot be fitted is reported as missing, not replaced. The
  primary hypotheses do not depend on it.
- Mechanical repairs of the builders (section 3) and any other departure from this document are
  recorded in `docs/decision_log.md` as post-registration decisions and listed in a
  "Deviations" section of the results, with their reasons. None is applied silently.

## 11. Reporting

- Study 1 is reported as registered; Study 2 reports all nine tests, the sensitivity analysis,
  the secondary analyses and the contamination table.
- Tables give percentages to one decimal; the text rounds further. Intervals are given in tables.
- The target journal uses double-anonymized review; the submitted paper cites anonymised copies
  of this registration and of the code, and the public records after acceptance.
- The paper defines "pre-registered" at its first use (Nosek et al., 2018, doi:10.1073/pnas.1708274114)
  and states the use of AI tools in its declaration.

## 12. Readiness at registration

Closed: confirmation data chosen and pinned (D2, D2a); authors and order (D20, D22); open points
on Chronos, weekly data, the stress test and the SPR origin (D21); builders (D24, D25a); runner
(D25, D25a); analysis and decision rules (D26, D26b, D26a); pseudo-split of the whole chain on
development data (D27, D27a); confirmation by the co-authors that the data were new to them,
literature read, and the rule for a dataset that cannot be used (D28); complementary metrics,
text clarifications and all code checks at commit d1cc993 on the reference machine (D29, D29a,
D29b, D29c). The first author reviewed and approved this document on 22 December 2026 (D30).
