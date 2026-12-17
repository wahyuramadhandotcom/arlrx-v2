"""Panel container and closure-aware history features (decisions D5 and D6).

Rows are held as a cube: period t = 0..T-1 (days, or weeks for weekly data) by series
u = 0..U-1. NaN in `Y` means "no record". Everything computed here for period t uses
information up to t - h only (h = forecast horizon, 1 by default).

Closures. A store-day is *closed* when the summed sales of the store's series are below
CLOSED_SHARE of the store's median training-day total. A closed day says nothing about
demand: it is masked out of the history features and never updates a model. It is used
only after the fact (for days <= t - h). A closure that is known in advance is recognised by
`planned_closures`: the same calendar date was closed in every earlier year on record; the
forecast for such a day is 0. Both rules are given to every model of the study, the
comparators included, so that no accuracy difference comes from closure handling alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

CLOSED_SHARE = 0.05


@dataclass
class Panel:
    Y: np.ndarray                    # T x U, model scale (log1p or scaled units)
    C: np.ndarray                    # T x U x q, covariates known for period t in advance
    cov_names: List[str]
    ids: np.ndarray                  # series codes (sorted)
    store: np.ndarray                # store index per series (closures are per store)
    t0: int                          # integer day of period 0 (days since 1970-01-01)
    i_val: int                       # first validation period
    i_test: int                      # first test period
    freq: str = "D"                  # "D" or "W"
    interact: Optional[int] = None   # covariate crossed with the day of week (structural key)
    log: bool = True                 # model scale is log1p of the original scale
    closed: np.ndarray = field(default=None)
    planned: np.ndarray = field(default=None)

    def __post_init__(self):
        if self.closed is None:
            self.closed = np.zeros(self.Y.shape, bool)
        if self.planned is None:
            self.planned = np.zeros(self.Y.shape, bool)

    @property
    def shape(self):
        return self.Y.shape

    def dates(self) -> pd.DatetimeIndex:
        step = 7 if self.freq == "W" else 1
        return pd.to_datetime(self.t0 + step * np.arange(self.Y.shape[0]), unit="D")


def to_panel(frame: pd.DataFrame, *, date: str, series: str, target: str, covariates: Sequence[str],
             store: str, val_start, test_start, freq: str = "D", interact: Optional[str] = None,
             log: bool = True, detect_closures: bool = True) -> Panel:
    step = 7 if freq == "W" else 1
    day = frame[date].to_numpy("datetime64[D]").astype(np.int64)
    t0 = int(day.min())
    if np.any((day - t0) % step):
        raise ValueError("dates are not on the period grid")
    t = (day - t0) // step
    ids, u = np.unique(frame[series].to_numpy(), return_inverse=True)
    T, U = int(t.max()) + 1, len(ids)
    if len(np.unique(t * U + u)) != len(frame):
        raise ValueError("duplicate series-period rows")
    Y = np.full((T, U), np.nan)
    Y[t, u] = frame[target].to_numpy(float)
    C = np.zeros((T, U, len(covariates)))
    for j, c in enumerate(covariates):
        C[t, u, j] = frame[c].to_numpy(float)
    st = np.zeros(U, np.int64)
    st[u] = np.unique(frame[store].to_numpy(), return_inverse=True)[1]
    idx = lambda d: int((np.datetime64(pd.Timestamp(d), "D").astype(np.int64) - t0) // step)  # noqa: E731
    p = Panel(Y=Y, C=C, cov_names=list(covariates), ids=ids, store=st, t0=t0, i_val=idx(val_start),
              i_test=idx(test_start), freq=freq, log=log,
              interact=None if interact is None else list(covariates).index(interact))
    if detect_closures:
        p.closed = store_closures(np.expm1(Y) if log else Y, st, p.i_val) & np.isfinite(Y)
        p.planned = planned_closures(p.closed, p.dates())
    return p


def store_closures(Y_orig, store, n_train: int, share: float = CLOSED_SHARE) -> np.ndarray:
    out = np.zeros(Y_orig.shape, bool)
    for s in np.unique(store):
        m = store == s
        tot = np.nansum(Y_orig[:, m], axis=1)
        has = np.isfinite(Y_orig[:, m]).any(axis=1)
        ref = tot[:n_train][has[:n_train] & (tot[:n_train] > 0)]
        if len(ref):
            out[:, m] = (has & (tot < share * np.median(ref)))[:, None]
    return out


def planned_closures(closed: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """True where the same calendar date was closed in every earlier year on record."""
    out = np.zeros_like(closed)
    key = dates.month.to_numpy() * 100 + dates.day.to_numpy()
    for k in np.unique(key):
        rows = np.flatnonzero(key == k)
        n_closed = np.zeros(closed.shape[1], int)
        for seen, r in enumerate(rows):
            out[r] = (seen > 0) & (n_closed == seen)
            n_closed += closed[r]
    return out


def _seasonal_lag(df: pd.DataFrame, m: int, h: int, tries: int = 3) -> np.ndarray:
    """Last value of the same season (multiple of m periods back, at least h), open days only."""
    k0 = int(np.ceil(h / m))
    out = df.shift(m * k0)
    for k in range(k0 + 1, k0 + tries):
        out = out.fillna(df.shift(m * k))
    return out.to_numpy()


def history(panel: Panel, h: int = 1, closure_aware: bool = True) -> Dict[str, np.ndarray]:
    """Four history features for the first stage, each T x U, from periods <= t - h."""
    Z = np.where(panel.closed, np.nan, panel.Y) if closure_aware else panel.Y
    df = pd.DataFrame(Z)
    s, (short, long, pmin) = df.shift(h), ((7, 28, 7) if panel.freq == "D" else (4, 13, 4))
    last = df.ffill().shift(h).to_numpy()
    r_s = s.rolling(short, min_periods=1).mean().ffill().to_numpy()
    r_l = s.rolling(long, min_periods=pmin).mean().ffill().to_numpy()
    out = {"last": last, "roll_short": r_s, "roll_long": np.where(np.isnan(r_l), r_s, r_l)}
    if panel.freq == "D":
        l7 = _seasonal_lag(df, 7, h)
        out["same_dow"] = np.where(np.isnan(l7), r_s, l7)
    return out


def extra_history(panel: Panel, h: int = 1) -> Dict[str, np.ndarray]:
    """Further history features for the second stage and the tree comparators."""
    df = pd.DataFrame(np.where(panel.closed, np.nan, panel.Y))
    s, (short, long) = df.shift(h), ((7, 28) if panel.freq == "D" else (4, 13))
    m = 7 if panel.freq == "D" else 1
    k0 = int(np.ceil(h / m))
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dow4 = np.nanmean(np.stack([df.shift(m * k).to_numpy() for k in range(k0, k0 + 4)]), axis=0)
    return {"lag_2s": df.shift(m * (k0 + 1)).to_numpy(), "sd_short": s.rolling(short, min_periods=3).std().to_numpy(),
            "sd_long": s.rolling(long, min_periods=short).std().to_numpy(), "season_mean4": dow4}
