# Data sources and licences

Licences and rules were checked on the date given, on the dataset's own page. No dataset is
redistributed by this repository; only SHA-256 manifests are tracked.

## Development data (decision D1)

| Code | Dataset | Source | Licence or rules (checked) | Files in | Manifest |
|---|---|---|---|---|---|
| PS | Pharma sales data | Kaggle dataset `milanzdravkovic/pharma-sales-data`, doi:10.34740/KAGGLE/DS/466126 | CC BY-NC 4.0 (dataset page, 2026-12-14): non-commercial research use with attribution | `data/raw/pharma-sales/` | `pharma_sales.sha256` (4 files) |
| RM | Rossmann Store Sales | https://www.kaggle.com/competitions/rossmann-store-sales | competition rules (2015): use for the purpose of the competition unless the website permits otherwise; no redistribution. Kept local only, as in the earlier study | `data/raw/rossmann/` | `rossmann.sha256` (3 files) |
| M5 | M5 Forecasting - Accuracy | https://www.kaggle.com/competitions/m5-forecasting-accuracy | competition rules, sections 7A (academic research permitted) and 7B (no redistribution) | `data/raw/m5/` | `m5.sha256` (6 files) |
| FAV | Corporacion Favorita Grocery Sales Forecasting | https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting | competition rules, sections 7A and 7B (as M5) | `data/raw/favorita/` | `favorita.sha256` (18 files, incl. `derived/store_family_daily.csv.gz` built by the earlier study) |

The four manifests are byte-identical copies of `data/manifests/` in the earlier study's
repository (`signal-aware-gating`), so the development data are exactly those of that study.

## Confirmation data (decision D2)

Chosen from licence and description only; see `docs/stage1_confirmation_data.md`.
Manifests `confirm_<name>.sha256` are added when the files are downloaded and hashed.

| Code | Dataset | Source | Licence or rules (checked 2026-12-14) | Official checksum or size |
|---|---|---|---|---|
| DFF | Dominick's Finer Foods, category Analgesics (`ana`): movement file, UPC file; store demographics file | James M. Kilts Center for Marketing, University of Chicago Booth School of Business, https://www.chicagobooth.edu/research/kilts/research-data/dominicks | "for academic research purposes only"; the Kilts Center must be acknowledged in every working paper or publication using the data. No redistribution right is granted, so the files are not redistributed | `wana_csv.zip` 31,702,949 bytes; `upcana.csv` 32,780 bytes (served gzip-encoded, 10,963 bytes on the wire; D2a); `demo_stata.zip` 168,854 bytes; manual PDF 10,182,109 bytes (HTTP headers, 2026-12-14) |
| IRPD | IRPD: Indonesian Retail Pharmacy Sales and Stock Transaction Dataset (2023-2025), **version 3** | Mendeley Data, doi:10.17632/w6zjtdjk9m.3 (Nugroho, Sudargo, Liong, Sutoyo; Binus University) | CC BY 4.0 (attribution). Versions 1 and 2 were withdrawn by the authors; only version 3 is used and it is pinned by its hash | zip 85,620,671 bytes, SHA-256 `b7c5b872746dadc37bb80fb03351e568449bb187cb809360442a02252da9d350` (Mendeley file record) |
| SPR | A dataset of aggregated daily sales of products in medium-sized supermarkets in western Parana (2019-2024), version 1 | Mendeley Data, doi:10.17632/48xv8626yv.1 (Perin, Ortoncelli, Marcon, Sampaio, Beal; UTFPR) | CC BY 4.0 (attribution) | `data.zip` 16,168,353 bytes, SHA-256 `7c14942a4412749737acfebeb117e0df4f8fa284aa49238eaa37e115e01e10d3`; `README.txt` 3,312 bytes, SHA-256 `05767757bdb0387eb1ac90113ec1bd619ef50040d6544820084d8d12b9e4f6d0` |

Required acknowledgements in the paper: the Kilts Center for Marketing (DFF); citation of
the two Mendeley datasets by DOI (IRPD, SPR); PharmaSales by its Kaggle DOI.
