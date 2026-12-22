# AR-LRX v2

Working title: *Adaptive first stages for residual hybrid demand forecasting: evidence from new
pharmaceutical and retail data* (D23). This repository is Study 2 of the paper; Study 1 is the
earlier pre-registered study in the repository `signal-aware-gating` (D20).

- **Status:** Stage 2 complete (`docs/stage2_design.md`). Stage 3 ablation complete, design frozen (D16, `docs/stage3_ablation.md`); deep-learning comparators complete (D17 to D19). Stage 4: confirmation builders, runner and analysis written and checked (D24 to D26a), whole chain run on a pseudo-split of the development data (D27, D27a), pre-registration approved (D30) and frozen at the tag `prereg-v2`; next, the confirmation run.
- **Pre-registration:** `prereg/PREREGISTRATION.md`, frozen at the git tag `prereg-v2` (commit 4ecef23) and archived on
  Zenodo, **doi:10.5281/zenodo.25513038** (D31). The confirmation data were not opened before this archive existed.
- **Design:** components are developed on four development datasets (PharmaSales,
  Rossmann, M5, Favorita); the frozen design is then tested once on confirmation datasets
  that were chosen, by licence and description only, before any of their contents was
  opened (decision D2).
- **Every decision** is logged with its date, basis and the data seen at the time in
  `docs/decision_log.md` (D1 onward).
- **Contact:** Wahyu Ramadhan, Universitas Islam Negeri Mataram, wahyu@uinmataram.ac.id.

## Relation to earlier work

AR-LRX is the residual hybrid model of Linear Regression and XGBoost published as
doi:10.22266/ijies2026.1130.54 (code: https://github.com/wahyuramadhandotcom/arlrx-code, tag
`v1.0-dissertation-code`). An earlier pre-registered study tested signal-aware gating of
AR-LRX on M5 and Favorita (results archive doi:10.5281/zenodo.25171726). Because M5 and
Favorita were the confirmation data of that study, they are **development data only** in
this repository and are never used as confirmatory evidence here (decision D1).

## Computing environment

| Item | Reference machine (official runs) |
|---|---|
| Operating system | Windows (same machine as the earlier study) |
| Language | Python 3.10.11 |
| Packages | exact versions in `requirements.txt` |
| Seed | 42 |

Tree-based models reproduce bit for bit only on the same operating system, so all reported
numbers come from the reference machine. A Linux machine is used for code tests only.

```
python -m venv .venv
.venv\Scripts\activate          (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python tools\s0_record_environment.py     writes results/stage0/environment_<os>.json
python tools\s0_verify_manifests.py       checks data/raw against data/manifests
```

`tools\s0_setup_and_check.bat` runs the three steps on Windows. The deep-learning comparators use a
separate environment, `.venv-dl`, with `requirements-dl.txt` (decision D9). Stage 2 checks and pilots:
`tools\s2_run_pilots.bat`. Stage 3 ablation (resumable): `tools\s3_run_ablation.bat`. Re-run by a co-author on his own computer: `docs/rerun_guide.md` (`tools\r0_rerun_setup.bat`, `tools\r1_rerun_confirm.bat`). The development scripts read the repository of the earlier study
(`signal-aware-gating`) from the sibling folder or from the path in `ARLRX_EARLIER`.

## Repository structure

```
src/arlrx2/          package code: paths, guard, panel and closures, stage1 (B), gate (A), stage2 (C), ablation registry;
                     Stage 3: splits, published first stages, ablation_fit, ablation_eval, reference lines
tools/               scripts numbered by stage (s0_* set-up and data checks, s1_* ...)
prereg/              pre-registration (written in Stage 4, frozen at tag prereg-v2)
docs/                decision log, data sources and licences, stage notes
data/manifests/      SHA-256 manifests of all raw data (tracked)
data/raw/            development datasets (not tracked)
data/confirm/        confirmation datasets (not tracked, locked until prereg-v2)
results/stage0/      environment record and manifest check
results/stage1/      download log of the confirmation data (no contents)
results/stage2/      component checks and exploratory pilots on development data
results/stage3/      code checks and ablation tables on development data
```

## Data

Development data are listed in `docs/data_sources.md` with source, licence and manifest.
None of the datasets is redistributed. The confirmation datasets and the reasons for their
choice are in `docs/stage1_confirmation_data.md` and decision D2.

**Confirmation-data lock.** Every loader of confirmation data calls
`src/arlrx2/guard.py`, which refuses to run unless the tag `prereg-v2` is part of HEAD and
`src/` and `tools/` have no uncommitted change. Before that, confirmation files may only be
downloaded unmodified and hashed with `tools/s1_fetch_confirm.py` (`data/confirm/README.md`).

## Licence

Code: MIT (`LICENSE`). Data: see `docs/data_sources.md`; each dataset keeps its own licence.
