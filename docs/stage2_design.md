# Stage 2: design of components A, B, C, the ablation and the comparators

Date: 2026-12-17. Decisions D3 to D14. All evidence in this document comes from the
**development data** (PharmaSales, Rossmann, M5, Favorita) and is **exploratory**: one test
split, mostly one seed, no significance test. No confirmation file was opened.
Numbers: `results/stage2/*_windows.csv`, run on the reference machine (D13). The Linux test run
(`*_linux.csv`) gives the same conclusions: everything without tree models is identical, tree
models differ by at most 0.33 % in panel RMSE.

## 1. What changed against the working plan, and why

| Plan (14 Dec) | Design (17 Dec) | Reason |
|---|---|---|
| A: w = w* x bootstrap share of R2u > 0 | A: empirical-Bayes weight per series (section 2) | R2u > 0 is algebraically the same as a least-squares weight above 1/2, so the share measures the wrong hypothesis (section 2.1) |
| B: library of first stages (linear, structural, ETS, ...), one chosen per series on validation | B: one adaptive regression with several half-lives, combined online (section 3) | choosing per series among the four stored hybrids on validation gave a panel RMSE 87.6 % worse than always using the linear one on Favorita and 4.7 % worse on M5; ETS was chosen for 542 of 1,187 Favorita series, and it fails on closed days there (earlier study, D33) |
| C: LightGBM with richer features | unchanged, plus the rule that every tree comparator gets the same features (section 4) | otherwise a gain from features would be read as a gain from the method |
| order of contributions A, B, C | **B, A, C** | B brings most of the gain; A brings protection and a small gain |

## 2. Component A: evidence-weighted gate (`src/arlrx2/gate.py`)

### 2.1 Why the earlier evidence measure fails

With r = y - S1 and correction c, R2u = 1 - sum (r-c)^2 / sum r^2. Hence

    R2u > 0   <=>   2 sum r c > sum c^2   <=>   w_hat = sum r c / sum c^2 > 1/2 .

R2u evaluates the *full* correction (w = 1). A correction that is useful at w = 0.3 has
R2u < 0 and is switched off. The equivalence was checked on all 5,028 series x first-stage
units of M5 and Favorita in the earlier study (no exception; `tools/s2_12_selection_pilot.py`). On Favorita 1,050 of the
1,914 units that the earlier main rule switched off had 0 < w_hat <= 1/2; on M5 3 of 39.
The soft variant of the working plan inherits the same threshold.

### 2.2 Definition

Per series i, in calendar blocks b of 7 days (4 weeks for weekly data):
w_hat_i = sum_b A_ib / sum_b D_ib with A = sum r c, D = sum c^2, and block variance s2_i.
Random-effects model over the panel: w_hat_i ~ N(w_i, s2_i), w_i ~ N(mu, tau2), tau2 by
Paule-Mandel. The pooled mean is discounted by its own evidence,
mu0 = mu max(0, 1 - var(mu)/mu^2). The gate of series i minimises over w in [0, 1]

    (SSE_i(w) - min SSE_i) / (D_i s2_i) + (w - mu0)^2 / tau2 ,

with the validation loss SSE_i of the clipped forecast. It contains the published gates as
limits: tau2 -> infinity gives the per-series scalar gate, tau2 = 0 a common (panel)
weight, and a panel without residual signal goes back to the first stage. There is no
threshold and no bootstrap. Constants fixed now: 7-day blocks, at least 4 blocks and 4
series, w_hat truncated to [-1, 2] when tau2 and mu are estimated, grid step 0.01.

### 2.3 Pilot (stored traces of the earlier study, nothing refitted)

Change against the per-series scalar gate in % (negative is better), averaged over cases;
"> 2 %" = series more than 2 % worse than the first stage alone.

| Rule | M5 geo | Favorita geo | Rossmann geo | PharmaSales geo | > 2 % Favorita | > 2 % PharmaSales | > 2 % Rossmann |
|---|---|---|---|---|---|---|---|
| ungated (w = 1) | -0.30 | +2.10 | -0.28 | +4.33 | 571 | 100 | 1,395 |
| panel gate (published) | -0.29 | +0.96 | +0.23 | -0.69 | 274 | 14 | 929 |
| per-series scalar gate | 0 | 0 | 0 | 0 | 199 | 30 | 511 |
| earlier main rule | +2.11 | +2.14 | n/a | n/a | 141 | n/a | n/a |
| plan of 14 Dec (soft) | +0.30 | +0.90 | n/a | n/a | 178 | n/a | n/a |
| **evidence-weighted gate** | **-0.15** | **-0.39** | **-0.45** | **-0.37** | 195 | 20 | 547 |
| without pooling | +0.05 | +0.34 | +0.72 | -0.18 | 187 | 21 | 358 |
| online version | -0.37 | -0.56 | -1.52 | -0.36 | 341 | 21 | 452 |

(M5 280 units, Favorita 4,748, Rossmann 10,035, PharmaSales 192; geo = geometric mean of
per-series RMSE ratios, original scale.)

Reading: the gate beats the scalar gate on all four datasets, but by less than half a
percent. It is the only rule that is never worse than the scalar gate on average while
keeping one definition for small noisy panels and large ones (the online version shares
this, at the price of more harmed series on Favorita). Protection is mixed: fewer
series are harmed than under the scalar gate on PharmaSales (20 against 30) and Favorita
(195 against 199), but more on Rossmann (547 against 511). It is a supporting contribution,
not the headline.

## 3. Component B: adaptive first stage (`src/arlrx2/panel.py`, `src/arlrx2/stage1.py`)

1. **Discounted ridge regression per series**, re-estimated every period, with intercept, day
   of week, day of week x structural key, known covariates and four history features.
   Half-lives: infinity, 364, 182, 91, 56 days (infinity, 52, 26, 13, 8 weeks).
2. **Online evidence weights.** The half-lives are combined, not selected. The weight of each
   is exp(-n/2 (MSE/MSE_min - 1)), from the series' own past one-step errors, discounted
   with a half-life of 182 days, n = number of 7-day blocks. A level shift moves weight to
   short half-lives without a break test. Background: averaging over estimation windows
   under breaks (Pesaran and Pick, 2011) and loss discounting in forecast combination
   (arXiv 2201.12045). **The combination rule itself is
   therefore not new; the claim is its use as the first stage of a gated residual hybrid.**
3. **Closures.** A store-day with sales below 5 % of the store's median training day is
   closed: it is removed from the history features and never updates the model. A date
   closed in every earlier year is forecast as 0.
4. **Prequential residuals.** Every stage-one forecast uses outcomes up to t-1 only, also in
   the training block, so stage two is trained on genuine out-of-sample errors and the
   cross-fitting of AR-LRX is not needed.
5. The horizon h is a parameter (checked for h = 1 and 7).

Pilot, stage one alone, panel RMSE on the test block of the published split:

| | M5 | Favorita | Rossmann |
|---|---|---|---|
| **adaptive stage one** | **90.35** | **336.2** | **952.3** |
| no discounting (infinite half-life only) | 91.21 | 371.4 | 948.4 |
| frozen after validation | 92.95 | 343.3 | 975.6 |
| without closure handling | 125.36 | 443.4 | same (closed days absent) |
| earlier AR-LRX hybrid: linear first stage with per-series scalar gate (M5, Favorita, earlier study); best of three first stages with panel gate (Rossmann, `gate_pilot`) | 92.07 | 381.0 | 1000.6 |
| earlier XGBoost / LightGBM alone (earlier study; Rossmann: AR-LRX study, corrected LightGBM) | 89.27 / 86.62 | 407.9 / 421.3 | 1017.8 / 1010.0 |

Reading: the first stage alone is already more accurate than the complete earlier hybrid on
all three panels. On M5 and Favorita most of this comes from closure handling,
less from discounting (Favorita 10 %, M5 1 %) and re-estimation in test time (2 to 3 %). On
Rossmann closed days are absent, so there the gain comes from the per-series regression itself. On Rossmann, discounting costs 0.4 %; on weekly
PharmaSales it costs 1.2 %. A reviewer will ask whether the gain is a method or data
cleaning; hence rule 4.1 below and the ablation rows B-noclosure and B-nodiscount.

Development notes (scratch runs on the test machine, kept for the record; not stored as files). (a) One dummy day of week was first left out as the
baseline; with a ridge penalty the result then depends on which day is left out (Rossmann
966.4 with Monday, 953.4 with Sunday). All seven days are now included, which is symmetric.
(b) Ridge penalty 0.1 / 1 / 10: panel validation RMSE M5 0.19533 / 0.19483 / 0.19630,
Rossmann 0.15626 / 0.15584 / 0.16147; the value 1 is kept.

## 4. Component C: second stage (`src/arlrx2/stage2.py`)

LightGBM on the prequential residual; published features plus eight closure-aware history
features (last open day, same weekday, means over 7 and 28 days, two-week lag, two
standard deviations, mean of four same weekdays); grid of four configurations (300 or 900
trees, 31 or 127 leaves, learning rate 0.05), chosen on validation; average of five seeds.

**4.1 Same-inputs rule.** LightGBM and XGBoost alone receive the same features, the same closure
rules, the same grid and the same five seeds as the second stage. The published versions are
reported as a separate line.

Pilot, one seed, panel RMSE (test block of the published split):

| Model | M5 | Favorita | Rossmann | PharmaSales daily | PharmaSales weekly |
|---|---|---|---|---|---|
| adaptive stage one alone | 90.35 | 336.2 | 952.3 | 1.012 | 1.018 |
| + correction, no gate, 31 / 127 leaves | 82.90 / 81.18 | 325.8 / 325.1 | 874.1 / 875.6 | 1.064 | 1.089 |
| **+ correction, evidence-weighted gate (full v2)**, 31 / 127 | **82.92 / 81.31** | **318.5 / 316.0** | **894.6 / 892.5** | **1.014** | **1.018** |
| stage one only as a feature, 31 / 127 | 83.12 / 81.25 | 358.8 / 350.5 | 867.9 / 862.1 | 1.053 | 1.088 |
| LightGBM alone, same inputs, 31 / 127 | 88.83 / 85.29 | 368.9 / 367.1 | 910.8 / 891.5 | 1.055 | 1.084 |

(PharmaSales in units of each product's training standard deviation; 31 leaves only.)

**What this supports, and what it does not:**
- Against LightGBM alone with the same inputs (127 leaves): M5 -4.7 %, Favorita -13.9 %,
  **Rossmann +0.1 %, a tie**. No claim of a general win over gradient boosting can be made yet.
- Panel RMSE is dominated by large series. By geometric mean of per-series RMSE the same
  differences are M5 -2.7 %, Favorita **-3.3 %** and Rossmann +0.5 %: the typical Favorita series gains
  far less than the panel figure suggests. Both measures are reported in every table.
- The gate is needed on PharmaSales (ungated +5.2 % and +7.0 % worse than stage one; gated
  +0.2 % and 0.0 %) and Favorita, is neutral on M5 and **costs about 2 % on Rossmann**.
- On PharmaSales the second stage adds almost nothing: the full model is no better than stage one,
  and the best gated variant (stage one also as a feature) gains 0.1 % daily and 0.5 % weekly in
  panel RMSE. The gate mainly prevents the loss.
- Using stage one as a plain feature of LightGBM is as good on M5 and better on Rossmann,
  and clearly worse on Favorita and PharmaSales. This is the hardest question a reviewer
  can ask about the residual structure, so it is a fixed row of the ablation.

### 4.2 Improvement round and change of the full model (D12)

One bounded round before Stage 3, aimed at the tie on Rossmann (`tools/s2_13_improvement_pilot.py`,
`results/stage2/improvement_pilot_windows.csv`). Three candidates were fixed before any was run:
averages of corrections from models with different targets (E1 residual + feature, E2 E1 + direct,
E3 residual with stage one as a feature + feature). All three beat the model of section 4 on
average. Controls with the **same number of fitted models** were then added, because averaging two
models helps by itself. Difference from LightGBM alone averaged over three seeds, evidence-weighted gate, %
(panel RMSE / geometric mean over series):

| Second stage (fitted models) | M5 | Favorita | Rossmann | PharmaSales daily | PharmaSales weekly |
|---|---|---|---|---|---|
| residual, as in section 4 (2) | -4.7 / -2.7 | -11.6 / -2.9 | +0.4 / +0.7 | -3.8 / -4.0 | -5.2 / -6.0 |
| **residual, stage one also as a feature, "aug" (2)** | **-5.1 / -3.1** | **-11.2 / -3.7** | **-1.3 / -1.0** | **-4.1 / -4.2** | **-5.6 / -6.3** |
| E3, two targets (2) | -5.1 / -3.0 | -10.1 / -3.7 | -1.7 / -1.4 | -4.1 / -4.3 | -5.7 / -6.3 |
| stage one only as a feature, gated (2) | -4.4 / -2.6 | -7.9 / -3.1 | -1.6 / -1.4 | -4.0 / -4.2 | -5.8 / -6.4 |
| stage one alone | +6.2 / +5.7 | -6.0 / +2.4 | +7.3 / +7.5 | -4.0 / -4.2 | -5.2 / -6.0 |

**Decision:** the two-target idea is rejected; with equal numbers of models it is no better than
"aug", which is simpler. The full model changes from "hybrid" to "aug". Costs and limits:
Favorita panel RMSE is 0.4 % worse than with the plain residual model, and more Favorita series
are more than 2 % worse than stage one (49 against 32 of 1,187). The lead on Rossmann is small
(about 1 %) and rests on one split and few seeds. The online gate improves the three large panels again
(Rossmann -2.1 / -1.8) but stays a candidate under the rules of section 5.
LightGBM alone and the full model always get the same number of seeds (five).

## 5. Ablation (`src/arlrx2/ablation.py`)

- **One factor at a time** from the full model: 21 rows (six gates, seven first stages, four
  second-stage changes, three structural alternatives, the full model).
- **2 x 2 x 2 factorial** from the published AR-LRX (panel gate, linear first stage, XGBoost on
  published features) to the full model (factor C includes stage one as an extra feature): main effects and interactions of A, B and C, which
  one-at-a-time rows cannot show.
- 26 distinct configurations, 16 distinct second-stage trainings; all gate rows reuse the
  same fitted corrections.
- Data: primary split and the four rolling origins of every development dataset. Reported:
  panel RMSE, geometric mean RMSSE ratio, series more than 2 % worse than stage one, worst
  series, two-way bootstrap intervals (series x 7-day blocks).

**Rules for freezing the design at the end of Stage 3 (fixed before its results):**
1. Score of a configuration = mean over the four datasets (PharmaSales daily and weekly count
   as one) of the mean log RMSSE ratio against the full model, averaged over the primary
   split and the four origins.
2. The full model above is kept unless an alternative has a score better by at least 0.5 %
   **and** is not worse by more than 0.5 % on any dataset. Below that, the simpler option stays.
3. The online gate replaces the validation gate only under rule 2 and if the number of series
   more than 2 % worse than stage one does not rise on PharmaSales or Favorita.
4. No new component is added after Stage 3 starts. Every configuration run is logged.

## 6. Deep-learning comparators

Requirements: global model, accepts known covariates, published, code maintained, runs on
the reference computer (Intel i7-6700T, 4 cores, no GPU), installs on Python 3.10.

| Model | Role | Decision |
|---|---|---|
| **N-HiTS** | modern MLP architecture, standard in recent retail comparisons | **selected, all datasets** |
| **TiDE** | encoder-decoder for series with covariates, cheap on CPU | **selected, all datasets** |
| LSTM | published reference on SPR (Perin et al., 2025) | selected, SPR only |
| **Chronos-3-mini**, zero-shot | pretrained foundation model; reviewers will expect one | selected with conditions 6.2 |
| TFT | covariates, but about ten times the cost of TiDE | excluded: cost |
| PatchTST, DLinear | no known covariates in the chosen library | excluded |
| Chronos-3 small, base, large | better accuracy | excluded: many cores or a GPU recommended by the model card |

Library: neuralforecast 3.3.0 with torch 2.14.1, chronos-forecasting 3.0.0, in a separate
environment `.venv-dl` (`requirements-dl.txt`), so that the main environment is not touched.

### 6.1 Cost
Measured on the reference computer (4 threads, synthetic series of the size of the real
panels, `results/stage2/dl_runtime_windows.csv`, D14). The estimate assumes 27,000 training
steps per dataset and split (four configurations and five final seeds, at most 3,000 steps
each; early stopping makes it less).

| Model | s per 100 steps, M5 / Favorita size | Upper estimate per dataset and split |
|---|---|---|
| TiDE | 20.7 / 26.5 | 1.6 to 2.0 h |
| N-HiTS (256 units) | 39.8 / 34.1 | 2.6 to 3.0 h |
| LSTM | 46.3 / 49.9 | 3.5 to 3.7 h |

The first estimate (50 min for TiDE and N-HiTS, 2.8 h for LSTM) was too low: it scaled a cloud
measurement by matrix-product speed. The SPR-size value of TiDE came out negative
(-17 s) and is **invalid**: the script subtracts two runs, and the overhead run was slowed down by
something else. The other SPR-size values carry the same uncertainty and are not used; cost
per step should not depend much on the number of series, since the batch size is fixed.
TFT stays excluded: it was ten times slower than TiDE in the cloud test.

Chronos-3-mini (46.4 M parameters), context 256: 16.6 windows/s without covariates and 3.0 with
three covariates; context 512 is half as fast. With covariates: all windows of M5 1.9 h; 200
series of Favorita 4.6 h and of SPR 6.0 h; all of Favorita 27 h. The 200-series sample of 6.2
is therefore necessary. Context 256.

**Plan:** the deep comparators do not influence the design, so in Stage 3 they run last, on the
primary split only, after the design is frozen: about 5 h per dataset for TiDE and N-HiTS at
most, overnight, resumable.

### 6.2 Fairness and leakage rules
1. One-step rolling forecasts over the same test rows, inputs up to t-1, same covariates,
   same closure rules (closed days masked in the loss, filled with the last open same weekday
   in the input; planned closures forecast 0).
2. Target log1p, squared-error loss, as for the trees. Grid: input 28 or 56 days, two sizes;
   early stopping and choice on validation; refit on training + validation with the chosen
   number of steps; five seeds averaged.
3. **Chronos: `cross_learning=False`.** In chronos-forecasting 3.0.0 the default is True: series in a
   batch share information. With rolling origins a batch holds later windows of the same
   series, so the default would leak test outcomes.
4. **Contamination table.** For each dataset and the pretrained model, the paper reports whether
   the data can be in the pretraining corpus. Known now: the model card gives a training
   cut-off of 15 January 2025 and names GiftEvalPretrain and chronos_datasets among the
   sources. SPR (published 17 April 2025) and IRPD (data to 2025) are later. Dominick's is
   **not settled**: it is part of the Chronos dataset collection, but is not named in the list of
   training sources. Until checked by hand in that list, DFF counts as possibly seen.

## 7. Consequences for prereg-v2

1. **SPR needs its own shift origin.** With a 70/15/15 split of 2019-2024 the pandemic onset lies
   in the training block, so the primary split cannot test adaptation to it. As with the
   earthquake origin of the earlier study, an additional origin is registered: test block from
   an externally dated event (WHO declaration, 11 March 2020), 84 days of validation before it.
   Training is then only about 11 months, which must be stated.
2. The primary hypotheses should be about the full model and component B; the gate is tested for
   protection (series harmed) and non-inferiority, not for a large accuracy gain.
3. LightGBM with the same inputs is the decisive comparator; the published AR-LRX is too weak a
   bar for a Q1 journal.
4. One-step forecasts only is a limitation for replenishment; h = 7 is a candidate secondary
   analysis (the first stage and the features already support it).
5. **Seen in the literature today:** arXiv 2610.25170 compares trees, pretrained models, TFT and a
   world-model on six Dominick's categories including analgesics (8 weeks ahead). Only a
   summary of the paper was read (general ranking, no analgesics number). The full text is not
   to be read before prereg-v2 is frozen; it is then cited as external reference for DFF.

## 8. Sources used for the choice of comparators

N-HiTS, TiDE, LSTM: neuralforecast documentation and releases. Retail comparisons: Hobor et al.
(2026), Croatian Operational Research Review 17(2), doi:10.17535/crorr.2026.0021; arXiv
2612.08361. Chronos-3: model card and TRAINING_DATA.md of amazon/chronos-3-base (Hugging Face,
read 2026-12-17). Perin et al. (2025), doi:10.5220/0013649800003967. Model selection and
break literature: Pesaran and Pick (2011), Forecast combination across estimation windows.
