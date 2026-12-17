# Stage 1: choice of the confirmation data (decision D2)

Date: 2026-12-14. Everything below was decided from dataset pages, licences, rules, data
documentation (README or manual) and file sizes. **No confirmation file was downloaded,
unpacked or opened.** What was seen is listed in section 5.

## 1. Criteria (fixed before the search)

Hard criteria (a candidate failing one is excluded):

- **K1 Licence.** Research use and publication of results are permitted without a paid
  subscription or a pre-publication review by the data provider.
- **K2 Frequency.** Daily or weekly series.
- **K3 Covariates.** At least calendar information plus one exogenous driver (price,
  promotion or holiday), so that the second stage and the augmented variant can be tested.
- **K4 Independence.** Not derived from a development dataset (PharmaSales, Rossmann, M5,
  Favorita) and not from the same retailer as one of them.
- **K5 Real data.** Recorded transactions, not simulated data.
- **K6 Not seen.** Never used or opened by the author (to be confirmed by the author).

Desirable criteria (used to rank eligible candidates):

- **W1** medicine demand (at least one dataset), retail demand (at least one dataset);
- **W2** a real level shift with an externally dated cause (for component B);
- **W3** a panel large enough for series-level inference (tens of series or more);
- **W4** a published forecasting result on the same data that can serve as an external
  reference;
- **W5** stable, citable access (DOI, versioned file, published checksum).

## 2. Candidates screened

| Candidate | Domain, frequency | Licence or rules | Outcome and reason |
|---|---|---|---|
| Dominick's Finer Foods, Analgesics (Kilts Center) | OTC analgesics, weekly, store x UPC, about 100 stores, 1989-1997; price, profit, deal code; store demographics | academic research only, acknowledgement required; free direct download | **selected (DFF)**: medicine, structured store panel with exogenous price and promotion like Rossmann; W2 weak |
| Dominick's Customer Count file, PHARMACY department | pharmacy department dollar sales, daily, per store | same as above | not used: same chain as DFF (not independent of it); every non-calendar variable is an outcome of the same day (customer counts, coupons) and could enter only lagged |
| IRPD, Indonesian retail pharmacy, version 3 (Mendeley, CC BY 4.0) | prescription and OTC medicines, transaction level (aggregated to daily), one pharmacy in Central Java, 2023-2025; calendar with moving Islamic holidays, price tier, stock movements | CC BY 4.0 | **selected (IRPD)**: real pharmacy medicine demand from Indonesia; weak covariates (promotion columns dropped by the authors, no price) and one outlet |
| Supermarkets in western Parana, Brazil, 2019-2024 (Mendeley, CC BY 4.0) | retail, daily, 1,000 top-selling products in each of two supermarkets; unit price, promotion flag, product cost, holiday | CC BY 4.0 | **selected (SPR)**: retail with the COVID-19 period inside the sample (W2), large panel (W3), published LR/LSTM/GRU results on 250 of its products (Perin et al., 2025, SciTePress) (W4), file checksums published (W5) |
| Rohlik Sales Forecasting Challenge v2 (Kaggle) | e-grocery, daily, about 5,390 product x warehouse series, 2020-2024; price, discounts | rules: data "solely for the purpose and duration of the Competition", no redistribution | **excluded (K1)**: no research-use permission; would add a second dataset with the legal weakness already carried by Rossmann |
| Rohlik Orders Forecasting Challenge (Kaggle) | warehouse orders, daily | same sponsor and rule type | excluded (K1); aggregated orders, not product demand |
| Store Sales - Time Series Forecasting (Kaggle) | Favorita stores | Kaggle | excluded (K4): same source as Favorita |
| Walmart Recruiting - Store Sales Forecasting (Kaggle) | weekly department sales | Kaggle competition rules | excluded (K4): same retailer as M5 |
| Global Pharmacy Sales Dataset 2020-2025 (Kaggle) | pharmacy, daily | not checked | excluded (K5): its description says it simulates sales patterns |
| Hierarchical sales data of an Italian grocery store (Mendeley/UCI, CC BY 4.0) | pasta, daily, 118 SKU, 2014-2018, promotion flag | CC BY 4.0 | reserve: eligible, but one product category, one covariate, no level shift, widely used |
| Monash Forecasting Archive | mixed domains | research use | not used: few covariates (fails K3 for most sets); kept for follow-up title L4 |
| Hospital pharmacy medication supply (Zenodo 21456323, CC BY 4.0) | 13 anonymised medicines, 48 months | CC BY 4.0 | excluded: frequency not stated, too few series |
| MIMIC-IV prescriptions (PhysioNet) | hospital orders | credentialed data use agreement | excluded: dates are shifted per patient, so calendar effects cannot be recovered (K3) |
| NHS English Prescribing Data / OpenPrescribing | primary-care prescribing, England | Open Government Licence v3 | excluded (K2): monthly only |
| NielsenIQ Retail Scanner (Kilts Center) | US retail incl. health products, weekly | paid institutional subscription; provider review of manuscripts | excluded (K1) |
| IRI Academic Dataset | US retail, weekly | access agreement | excluded: no medicine category (W1) and restricted access |
| Single community pharmacy around COVID-19 (GitHub `ahkheniche/pharmacy-covid-analysis`) | one daily revenue series, 17 months, rescaled | not stated | excluded: one series, revenue not demand, no licence |

## 3. Selected confirmation datasets

| Code | Role | Unit of series (to be fixed in prereg-v2) | Main covariates | Why it tests what 4b claims |
|---|---|---|---|---|
| DFF | medicine, structured panel | store x week, analgesics category (aggregated over UPCs) | price index, share of UPCs on deal, holidays, store demographics (static) | store and promotion keys mirror the Rossmann structure on which the structural first stage was strongest; tests component A where the second stage has real exogenous drivers |
| IRPD | medicine, Indonesian pharmacy | day x product group or top products (rule fixed in prereg-v2) | day of week, national and moving Islamic holidays (Eid al-Fitr, Eid al-Adha), price tier, lagged stock | real medicine demand in the setting of the dissertation; closure days around Eid test the handling of closed days in component B |
| SPR | retail with a real level shift | product x day, two supermarkets | lagged price, lagged promotion, holiday, day of week | the COVID-19 period (externally dated, from March 2020) gives a real level shift for component B; 2,000 series give power for series-level inference |

Three datasets instead of the minimum two: one of the two medicine datasets (DFF) has rich
covariates but old data from one US chain; the other (IRPD) is recent, Indonesian, real
pharmacy demand but with weak covariates and one outlet. Neither alone carries the medicine
claim; together they cover each other's weakness. Which hypothesis is primary on which
dataset is fixed in prereg-v2.

## 4. Pre-specified handling rules (apply before prereg-v2)

1. **Download and hash only.** `tools/s1_fetch_confirm.py` places the files unmodified in
   `data/confirm/<code>/`, hashes them while downloading and writes
   `data/manifests/confirm_<code>.sha256`. For IRPD and SPR the hash must equal the SHA-256
   published by Mendeley (`docs/data_sources.md`); otherwise the file is kept as
   `*.rejected`, no manifest is written, and the event is logged. DFF has no published
   checksum, so its first download fixes the manifest and later checks compare with it.
2. **No unpacking.** Zip files stay packed. Exception: documentation members (`README.md`,
   `README.txt`, the DFF manual) may be read, because the rules of 4b allow descriptions to
   be seen; each reading is logged as a decision with the file's hash.
3. **Never open** the IRPD `EDA Notebook/` folder or its figures, before or after the
   registration: its plots cover the whole period, including the future test block.
4. **Leakage audit planned now, run after prereg-v2 on the training block only:**
   - SPR: `OnPromotion` is forced to 0 and `UnitValue`, `ProductCost` are forward-filled on
     days without sales (README). Same-day values therefore reveal whether a sale happened,
     the same mechanism as Rossmann `Customers`. They enter only lagged (at least one day).
     `Holiday` is exogenous.
   - IRPD: stock balances are updated by the same day's sales; they enter only lagged.
     Days with no records (e.g. Eid al-Fitr) are closure days, not zero demand.
   - DFF: deal codes are not set consistently (manual); records with `OK = 0` are excluded,
     as in the manual; whether price is recorded in weeks without movement is checked on the
     training block before price enters as a covariate.
5. **Level shift dates come from outside the data** (e.g. WHO pandemic declaration on
   11 March 2020; Parana state decrees), never from looking at the series.
6. **Not redistributed.** Although IRPD and SPR are CC BY 4.0, no confirmation file is
   committed or archived; the paper cites the DOIs and this repository tracks the hashes.
   (IRPD contains anonymised patient codes and its earlier versions were withdrawn.)

## 5. What was seen during Stage 1

- Dataset pages, licences and competition rules of every candidate in section 2.
- DFF: the Kilts Center page and the data manual (variables, week calendar, category list,
  terms). HTTP headers (sizes) of the DFF files. No data file was requested.
- IRPD: the version 3 landing page (description, file list with row and column counts,
  processing and privacy notes, licence) and the Mendeley file record (name, size, SHA-256).
- SPR: the landing page, the Mendeley file records (sizes, SHA-256) and `README.txt`
  (columns, construction rules, number of products per category). The README shows a
  three-row example from 2019 (one product, May and June 2019); no other value was seen.
- Kaggle, Rohlik v2: the Rules page only (the Data tab was not opened).
- PharmaSales (development): the Kaggle page, to read its licence.

## 6. Risks recorded now

- **IRPD stability:** versions 1 and 2 were withdrawn within two months; version 3 could be
  withdrawn too. The local copy pinned by its hash is kept by the author; if version 3 is
  withdrawn before the runs, IRPD is dropped and this is reported, not replaced.
- **DFF age:** 1989-1997 data. Defended as a classic, openly documented panel with
  exogenous price and promotion; recent medicine demand is covered by IRPD.
- **SPR has no medicine category**; its role is retail and the level shift only.
- **K6** rests on the author's confirmation that none of the three datasets was used or
  opened before (pending, see D2).
