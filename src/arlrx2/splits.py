"""Stage 3 splits: the published primary split and four rolling origins (decisions D10, D15).

An origin has the same definition as in the earlier studies (`sag.origins`, AR-LRX exp07):
test block = the last `test` periods ending on `test_end`, validation = the `val` periods
before it, training = everything earlier, later rows dropped. Origin k (0 = latest) ends
k test blocks before the last period.

    M5, Favorita, Rossmann   test 42 days,  validation 84 days
    PharmaSales daily        test 90 days,  validation 180 days
    PharmaSales weekly       test 13 weeks, validation 26 weeks

`Cell` is one dataset at one split. Closures are re-detected with the training block of that
split, because the reference level (median training day) must not use later days.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .devdata import DevData
from .panel import Panel, planned_closures, store_closures

SPLITS = ("primary", "roll0", "roll1", "roll2", "roll3")
ORIGIN = {"pharma_daily": (90, 180), "pharma_weekly": (13, 26)}      # (test, validation) periods
ORIGIN_DEFAULT = (42, 84)
DETECT = ("m5", "favorita")                # closed days are in the data only here


def bounds(name: str, p: Panel, split: str):
    """(first validation period, first test period, end of the test block, exclusive)."""
    T = p.shape[0]
    if split == "primary":
        return p.i_val, p.i_test, T
    te, va = ORIGIN.get(name, ORIGIN_DEFAULT)
    end = T - int(split[-1]) * te
    out = (end - te - va, end - te, end)
    if split not in SPLITS or out[0] <= 0:
        raise ValueError(split)
    return out


@dataclass
class Cell:
    name: str
    split: str
    full: Panel                 # all periods, with the closures of this split
    panel: Panel                # periods up to the end of the test block
    t: np.ndarray
    u: np.ndarray
    y: np.ndarray
    base: np.ndarray            # published columns of the dataset, float32
    base_names: List[str]
    tr: np.ndarray
    va: np.ndarray
    te: np.ndarray
    open: np.ndarray            # row is not a closed day
    memo: Dict = field(default_factory=dict)

    @property
    def rows(self):
        return self.t, self.u

    @property
    def block(self) -> int:
        return 7 if self.panel.freq == "D" else 4

    def inverse(self, x):
        return np.expm1(x) if self.panel.log else np.asarray(x, float)

    def describe(self) -> Dict:
        d, p = self.panel.dates(), self.panel
        f = lambda i: str(d[i].date())  # noqa: E731
        return {"train": [f(0), f(p.i_val - 1)], "validation": [f(p.i_val), f(p.i_test - 1)],
                "test": [f(p.i_test), f(p.shape[0] - 1)], "n_series": int(p.shape[1]),
                "rows": [int(self.tr.sum()), int(self.va.sum()), int(self.te.sum())]}


def make_cell(d: DevData, split: str) -> Cell:
    i_val, i_test, end = bounds(d.name, d.panel, split)
    p = d.panel
    closed, planned = p.closed, p.planned
    if d.name in DETECT:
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


def subset_series(d: DevData, keep) -> DevData:
    """Dataset restricted to the series positions `keep` (smoke tests only). Whole stores
    should be kept, because closures are detected per store."""
    keep = np.sort(np.asarray(keep))
    p = d.panel
    q = dataclasses.replace(p, Y=p.Y[:, keep], C=p.C[:, keep], ids=p.ids[keep], store=p.store[keep],
                            closed=p.closed[:, keep], planned=p.planned[:, keep])
    t, u = d.rows
    m = np.isin(u, keep)
    return DevData(d.name, q, (t[m], np.searchsorted(keep, u[m])), d.base[m], d.base_names)
