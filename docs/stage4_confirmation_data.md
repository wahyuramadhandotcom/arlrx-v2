# Stage 4, step 6a: builders of the confirmation data (DFF, IRPD, SPR)

Decision D24. Code: `src/arlrx2/confirmdata.py`. Checks: `tools/s4_00_confirmdata_check.py`
(dummy files only), results in `results/stage4/confirmdata_check_<os>.json`.

The builders were written **from the documentation only**, before `prereg-v2`. No data file
of DFF, IRPD or SPR was opened, unpacked or summarised. Every loader calls
`guard.assert_confirmation_unlocked()` first; the builders `build_*` call it too whenever a
path lies inside `data/confirm/`.

## 1. What was read for this step

| Source | File | SHA-256 | Read |
|---|---|---|---|
| DFF | `dominicks_manual_and_codebook.pdf` (single file) | `d8dc133b...25700` (manifest) | text extracted; parts 4 (movement file), 5 (download table), 8 (week decode table) and the Analgesics category page (641 UPCs, weeks 1 to 399, 7,204,604 observations) |
| SPR | `README.txt` (single file) | `05767757...6f0` (manifest) | whole file (already read in Stage 1) |
| IRPD | `README.md` inside `irpd_v3.zip` | `e4b83f27e6cc5ca355412f8a94016785a697951e299a0a711705f6f893b056c2` | whole file |
| IRPD | `processing script/generate_processed.py` inside `irpd_v3.zip` | `36ebb61d05767f64fdf56d19d206291d8a514174c0fcedc39ffbb2d64fb32fe8` | whole file (column names, types and cleaning rules of the processed files) |
| IRPD | `processing script/generate_raw.py` | `8665e4a8a3bed3ac92840b08d0e1ea941cbda70853ee7d64b6700e418cc5a127` | **not read** (hashed only) |
| all | member lists of `irpd_v3.zip`, `data.zip`, `wana_csv.zip`, `demo_stata.zip` | | names and sizes from the zip directory, no member unpacked. IRPD `EDA Notebook/`: number of members only (6), names not displayed. SPR: count (2,003 entries) and the first three names |

Outside sources: the joint decrees (SKB) on Indonesian national holidays and collective
leave for 2023 to 2025 (setkab.go.id for 2024; indonesiabaik.id for 2025; detik.com for the
amended 2023 list; kemenkopmk.go.id and antaranews.com for the 2025 amendment adding
18 August). Read 2026-12-21.

**Facts about the confirmation periods that became known from this documentation** (recorded
so that the registration states what was known):
- IRPD (`README.md`): days without sales records (1 January 2023, 2024, 2025; Eid al-Fitr
  22 April 2023, 10 April 2024, 31 March 2025; 9 and 10 October 2025, pharmacy closed);
  stock-take spikes in July 2023 and on 14 August 2025; counts of processed rows, of lines
  with expiry dates before the sale date, of negative stock rows, and the share of lines
  without a drug class (99.7 %) or category (17.5 %). No sales quantity, total or trend.
- SPR: the zip folders are named `data/Market 1/` (with a space), not `Market1/` as in the
  README; the builder accepts both.
- DFF: the manual's "special events" column of the week table differs from the calendar
  date of the holiday in 10 of 62 event weeks (Easter 6, Presidents Day 3, Halloween 1; for
  example Easter 1990 is marked in week 28, which ends 28 March 1990, three weeks before
  Easter). The builder uses the calendar dates (section 3).

## 2. Rules common to the three datasets

| Item | Rule |
|---|---|
| Target | demand per series and period, log1p scale (as M5, Favorita, Rossmann); NaN = no record |
| Series start | first record (DFF) or first sale (IRPD, SPR); earlier periods are no record |
| Rows | series x period with a record; the first 7 days (weekly: 4 weeks) of the grid and of each series only feed the history columns (as M5) |
| Primary split | 70/15/15 of the period grid, as in the earlier studies |
| Rolling origins | four, as D15: test 42 / validation 84 days (IRPD, SPR), 13 / 26 weeks (DFF) |
| SPR pandemic origin | separate dataset `spr_pandemic` (D21e): validation 2019-12-18 to 2020-03-10, test 2020-03-11 to 2020-04-21, later days dropped; selection repeated on its own training block |
| Selection | training block only, over its last 365 days (weekly: 52 weeks; shorter blocks: the whole block). A series qualifies with demand > 0 in at least 50 % of the open periods of that window (no record and days before the series start count as no demand). Qualifiers are taken in the order of one random permutation of all series (seed 20261221), at most 300 (IRPD) or 250 per market (SPR); DFF has no cap |
| Base columns (v1) | Store (= series index), calendar (daily: day of week, day of month, month; weekly: month), the covariates, `Sales_lag1` (last recorded log value), `Sales_roll7` / `Sales_roll4` (mean of the recorded log values of the previous 7 days / 4 weeks) |
| Covariates (`Panel.C`) | known before the period; same-day values that exist only when something sold are never used |
| Closures | IRPD and SPR: the rule of `arlrx2.panel` per pharmacy / market, on the training block of the split; days without any record in the file are zero demand so that the rule finds them. DFF: no detection |
| Structural key | `interact = Holiday` for IRPD and SPR (day of week x holiday in the adaptive stage); keys of the published structural stage: Store, DayOfWeek (DFF: Store) |

## 3. Per dataset

**DFF** (Analgesics movement file `wana.csv` inside `wana_csv.zip`; columns upc, store, week,
move, qty, price, sale, ok, plus price_hex and profit_hex, matched case-insensitively).
Series = store; demand = sum of `move` over the store's UPCs in the week. A store-week with
no row, or with any row whose `ok` is not 1, is no record (manual: flagged data are not
used). Week w starts on 1989-09-14 + 7(w - 1), a Thursday (manual part 8; checked against
all 393 rows of the table that could be parsed). Covariates over rows with ok = 1 and
price > 0: **DealShare** = share of rows with sale code B, C or S; **PriceIndex** = mean of
log(unit price / the UPC's median unit price over the training block), unit price =
price / qty (manual part 4, remark 2); **Holiday** = the week contains New Year, Presidents
Day, Easter, Memorial Day, 4 July, Labor Day, Halloween, Thanksgiving or Christmas (the
events of the week table, at their calendar dates). **Leakage audit** (Stage 1 rule 4.4),
applied by the code on the training block: if fewer than 1 % of the rows with ok = 1 and
price > 0 have move = 0, rows exist only when something sold; DealShare and PriceIndex then
enter lagged one week. Otherwise same week (the chain sets prices for the next week, manual
part 4, remark 3). The store demographics file and `upcana.csv` are not used.

**IRPD** (`processed_dataset/sales_processed.csv` inside `irpd_v3.zip`; columns Date,
DrugCode, Unit, Quantity). Series = DrugCode x Unit, because quantities are in each
product's own selling unit (README) and must not be added across units. Daily demand =
sum of Quantity over the day's lines with Quantity > 0 (returns and corrections excluded).
Quantity is parsed in the Indonesian format (dot thousands, comma decimal) if it is not
already numeric, as in `generate_processed.py`. Covariates: **Holiday** (national holidays
and collective leave by the SKB) and **Ramadan** (1 Ramadan to the day before Eid al-Fitr).
Not used: price, discounts and stock (same-day values exist only when something sold; the
stock balances of two storage locations are interleaved, README). The `EDA Notebook/`
folder is never opened.

**SPR** (`data.zip`, one CSV per product in `Market N/` folders, names
`<barcode>_<category>.csv`). Series = market x barcode, stratum = market. Covariates:
**Holiday** (per market: 1 if any product file of the market marks the day),
**Promo_lag1** = OnPromotion of the previous day, **Price_lag1** = log(UnitValue of the
previous day / the series' median UnitValue over the training block). Same-day
OnPromotion, UnitValue and ProductCost are not used (forced or forward-filled on days
without sales, README); ProductCost is not used at all.

## 4. After the registration

Only mechanical repairs are allowed (file or member names, encodings, column names, date
formats), each recorded in the decision log as a deviation with its reason. The selection
rule, the window, the threshold, the caps, the seed, the covariates and the audit threshold
may not change. If a dataset cannot be built at all, this is reported, not replaced.

## 5. For step 6b

`splits.py` and `devdata.py` are part of the code hash of the stored Stage 3 jobs and stay
unchanged. The confirmation runner therefore needs its own split wrapper: origin lengths
from `confirmdata.ORIGINS`, closure re-detection per split for IRPD and SPR
(`confirmdata.DETECT`), and the pandemic origin as the primary split of `spr_pandemic`.
The seasonal naive line of `reference.py` uses Store, DayOfWeek and Promo; for the
confirmation data it must use the keys that exist (weekly DFF: the value 52 weeks
earlier, as weekly PharmaSales).
