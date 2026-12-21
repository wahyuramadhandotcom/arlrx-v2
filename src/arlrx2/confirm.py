"""Confirmation runs (Stage 5): cells, splits and the job plan of the registered tests (D25).

The confirmation uses the frozen design (D16) and the code of Stage 3 unchanged. What
differs from Stage 3 is only how a cell is made, because `splits.py` and `devdata.py` are
part of the code hash of the stored Stage 3 jobs and stay as they are:

  * origin lengths come from `confirmdata.ORIGINS` (DFF: 13 test and 26 validation weeks;
    IRPD and SPR: 42 and 84 days), with the same definition as `splits.bounds`;
  * closed days are detected again with the training block of each split wherever the
    dataset has closures (`confirmdata.DETECT`: IRPD, SPR), as `splits.make_cell` does for
    M5 and Favorita;
  * the SPR pandemic origin is the dataset `spr_pandemic`, whose primary split is that origin
    (D21e); it has no rolling origins and no 91-day refit (its test block has 42 days).

Job plan: every second-stage training of the Stage 3 registry (one-factor rows, the 2 x 2 x 2
factorial, XGBoost with the same inputs) on every cell, and LightGBM refitted every 91 days
(13 weeks for DFF) on the primary split. The jobs are those of `ablation_fit.run_job`,
unchanged; only `resolve` uses the closure flags of the confirmation datasets, so that the
row "B-noclosure" is fitted where a dataset has closures (IRPD, SPR) and equals the full
model where it has none (DFF).
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import ablation_fit as F
from . import confirmdata as CD
from .ablation import FACTORIAL, ONE_OUT, training_key
from .panel import planned_closures, store_closures
from .splits import SPLITS, Cell
from .stage2 import SEEDS

DATASETS = ("dff", "spr_pandemic", "irpd", "spr")             # order of the runs: small first
FILES = {"dff": "wana_csv.zip", "irpd": "irpd_v3.zip", "spr": "data.zip", "spr_pandemic": "data.zip"}
CONFIRM_SOURCES = ("confirmdata.py", "confirm.py")


def splits_of(dataset: str) -> tuple:
    return ("primary",) if dataset == "spr_pandemic" else SPLITS


def fit_code() -> str:
    """Hash of everything that produces a confirmation job."""
    return F.code_hash(F.FIT_SOURCES + CONFIRM_SOURCES)


# ------------------------------------------------------------------------------- data
def load(name: str, source: Optional[Path] = None) -> CD.ConfirmData:
    """The registered dataset (guarded), or a dataset built from the archives in `source`
    (dummy files for the code checks; a folder inside data/confirm/ is guarded as well)."""
    if source is None:
        return CD.load(name)
    f = Path(source) / FILES[name]
    if name == "dff":
        return CD.build_dff(f)
    if name == "irpd":
        return CD.build_irpd(f)
    return CD.build_spr(f, pandemic=name == "spr_pandemic")


def origin_key(name: str) -> str:
    return name.split("_")[0]


def bounds(name: str, p, split: str):
    """(first validation period, first test period, end of the test block, exclusive)."""
    T = p.shape[0]
    if split == "primary":
        return p.i_val, p.i_test, T
    if name == "spr_pandemic" or split not in SPLITS:
        raise ValueError(f"{name} has no split {split}")
    te, va = CD.ORIGINS[origin_key(name)]
    end = T - int(split[-1]) * te
    out = (end - te - va, end - te, end)
    if out[0] <= 0:
        raise ValueError(split)
    return out


def make_cell(d, split: str) -> Cell:
    """As `splits.make_cell`, with the origins and closure flags of the confirmation data."""
    i_val, i_test, end = bounds(d.name, d.panel, split)
    p = d.panel
    closed, planned = p.closed, p.planned
    if CD.DETECT[d.name]:
        closed = store_closures(np.expm1(p.Y) if p.log else p.Y, p.store, i_val) & np.isfinite(p.Y)
        planned = planned_closures(closed, p.dates())
    full = dataclasses.replace(p, i_val=i_val, i_test=i_test, closed=closed, planned=planned)
    cut = dataclasses.replace(full, Y=p.Y[:end], C=p.C[:end], closed=closed[:end], planned=planned[:end])
    t, u = d.rows
    m = t < end
    t, u = t[m], u[m]
    if np.any(np.diff(t) < 0):
        raise ValueError("rows must be sorted by period")
    return Cell(name=d.name, split=split, full=full, panel=cut, t=t, u=u, y=cut.Y[t, u], base=d.base[m],
                base_names=list(d.base_names), tr=t < i_val, va=(t >= i_val) & (t < i_test), te=t >= i_test,
                open=~cut.closed[t, u])


# --------------------------------------------------------------------------- job plan
def resolve(key: tuple, dataset: str) -> tuple:
    key = tuple(key[:-1]) + (len(SEEDS),)
    if key[0] == "adaptive_noclosure" and not CD.DETECT[dataset]:
        key = ("adaptive",) + key[1:]
    return key


def applicable(key: tuple, dataset: str) -> bool:
    """ETS needs regularly spaced series. DFF series can have weeks without a record (flagged
    weeks, stores that close for a time), so the ETS first stage is not used on DFF, as on
    Rossmann in Stage 3 (D15b)."""
    return not (key[0] == "ets" and dataset == "dff")


def plan(dataset: str, split: str) -> List[str]:
    """Names of the jobs of one cell, full model first (same names as Stage 3)."""
    keys = [training_key(c) for c in [*ONE_OUT.values(), *FACTORIAL.values()]] + list(F.EXTRA.values())
    out = []
    for k in keys:
        if k == (None,) or not applicable(k, dataset):
            continue
        n = F.job_name(resolve(k, dataset))
        if n not in out:
            out.append(n)
    if split == "primary" and dataset != "spr_pandemic":
        out.append("none__lightgbm__v2__refit91")
    return out


def run_job(cell: Cell, name: str, **kw):
    out = F.run_job(cell, name, **kw)
    out["meta"]["code"] = fit_code()
    out["meta"]["stage3_code"] = F.code_hash()
    return out


__all__ = ["DATASETS", "applicable", "bounds", "fit_code", "load", "make_cell", "plan", "resolve", "run_job", "splits_of"]
