"""Published AR-LRX first stages and feature columns, used as ablation levels (D10, D15).

The code of the earlier studies is imported unchanged through `arlrx2.devdata.earlier_repo`:
first stages `linear` and `structural` with chronological cross-fitting (AR-LRX) and the
per-series ETS first stage (`sag.ets_panel`).

A first stage is returned as two row vectors, because the published stages are estimated
twice:
    p1   training rows: forecasts that train stage two in phase 1; validation rows: forecasts
         of the model estimated on the training block;
    p2   training + validation rows: forecasts that train the final stage two; test rows:
         forecasts of the model estimated on training + validation.
NaN = no forecast (burn-in, or not defined in that phase). For the adaptive first stage both
vectors are the same prequential forecasts.

PharmaSales. Published AR-LRX fits one model per product on its own columns (lag 1 to k and
the mean of the last k periods, k = argmax PACF on the training block). `pharma_v1` builds
exactly these columns for the eight-product panel: lags above a product's k are NaN.
First stages are fitted per product, as published. There is no published structural stage for
PharmaSales (no store or promotion); the same code then uses product x day of week
(weekly: product).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .devdata import earlier_repo
from .splits import Cell

PACF_LAGS = 26
SEASON = {"D": 7, "W": 52}


class NotApplicable(RuntimeError):
    """The level is not defined for this dataset."""


def earlier():
    """(arlrx module, protocol module, sag.series_gate) of the earlier study."""
    import sys
    p = str(earlier_repo() / "src")
    if p not in sys.path:
        sys.path.insert(0, p)
    from sag import series_gate as SG
    from sag.trace import A, P
    return A, P, SG


# ----------------------------------------------------------------- published columns (v1)
def pharma_lags(cell: Cell) -> np.ndarray:
    """Number of lags per product, from the training block of the split only."""
    _, P, _ = earlier()
    Y = cell.panel.Y[: cell.panel.i_val]
    return np.array([max(1, P.select_lag(Y[:, j], rule="pacf_train", ratios=(1.0, 0.0, 0.0), nlags=PACF_LAGS))
                     for j in range(Y.shape[1])])


def pharma_v1(cell: Cell) -> Tuple[np.ndarray, np.ndarray]:
    """(n x (1 + PACF_LAGS + 1) matrix: product, lags, rolling mean; lags per product)."""
    import pandas as pd
    k = pharma_lags(cell)
    df = pd.DataFrame(cell.panel.Y)
    cols = [cell.u.astype(float)]
    for lag in range(1, PACF_LAGS + 1):
        v = df.shift(lag).to_numpy()[cell.t, cell.u]
        cols.append(np.where(lag <= k[cell.u], v, np.nan))
    roll = np.column_stack([df[j].shift(1).rolling(int(k[j])).mean() for j in range(len(k))])[cell.t, cell.u]
    cols.append(np.where(k[cell.u] > 1, roll, np.nan))       # k = 1: equal to lag 1, dropped as published
    return np.column_stack(cols), k


def v1_features(cell: Cell) -> np.ndarray:
    if cell.name.startswith("pharma"):
        return pharma_v1(cell)[0].astype(np.float32)
    return cell.base


# ------------------------------------------------------------------ published first stages
def _two_phases(stage1, X, y, n_tr, n_va, A):
    """`stage1` as in AR-LRX; rows are train, validation, test in this order."""
    p1, p2 = np.full(len(y), np.nan), np.full(len(y), np.nan)
    p1[:n_tr] = A._cross_fitted_stage1(stage1, X[:n_tr], y[:n_tr])
    p1[n_tr:n_va] = stage1(X[:n_tr], y[:n_tr], X[n_tr:n_va])[1]
    p2[:n_va] = A._cross_fitted_stage1(stage1, X[:n_va], y[:n_va])
    p2[n_va:] = stage1(X[:n_va], y[:n_va], X[n_va:])[1]
    return p1, p2


def published_stage1(cell: Cell, kind: str, n_jobs: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    A, _, _ = earlier()
    if kind == "ets":
        return _ets(cell, n_jobs)
    if kind not in ("linear", "structural"):
        raise ValueError(kind)
    if kind == "linear" and cell.name.startswith("pharma"):
        X, k = pharma_v1(cell)
        p1, p2 = np.full(len(cell.y), np.nan), np.full(len(cell.y), np.nan)
        for j in range(cell.panel.shape[1]):
            r = np.flatnonzero((cell.u == j) & (cell.t >= k[j]))
            c = [a for a in range(1, X.shape[1]) if np.isfinite(X[r, a]).all()]
            f = A.make_stage1("linear", [f"x{a}" for a in c])
            p1[r], p2[r] = _two_phases(f, X[np.ix_(r, c)], cell.y[r], int(cell.tr[r].sum()),
                                       int((cell.tr | cell.va)[r].sum()), A)
        return p1, p2
    X = cell.base.astype(float)
    return _two_phases(A.make_stage1(kind, cell.base_names), X, cell.y, int(cell.tr.sum()),
                       int((cell.tr | cell.va).sum()), A)


def _ets(cell: Cell, n_jobs: int):
    if cell.name == "rossmann":
        raise NotApplicable("ETS needs regularly spaced series; Rossmann has no rows for closed days")
    from sag.ets_panel import ets_stage1_panel
    n_tr, n_va = int(cell.tr.sum()), int((cell.tr | cell.va).sum())
    r = ets_stage1_panel(cell.y, cell.t, cell.panel.ids[cell.u], n_tr, n_va, sp=SEASON[cell.panel.freq], n_jobs=n_jobs)
    p1, p2 = np.full(len(cell.y), np.nan), np.full(len(cell.y), np.nan)
    p1[:n_tr], p1[n_tr:n_va] = r["s1_train_fwd"], r["s1_val"]
    p2[:n_va], p2[n_va:] = r["s1_trainval_fwd"], r["s1_test"]
    return p1, p2
