"""Confirmation datasets DFF, IRPD and SPR as `Panel` datasets (decisions D2, D21, D24).

Written from the documentation only, before the registration: the Dominick's data manual
(DFF), `README.md` and `processing script/generate_processed.py` inside the IRPD archive, and
the SPR `README.txt` (what was read, with hashes: D24). No data file was opened when this
code was written; it was tested on dummy files with the documented layout
(`tools/s4_00_confirmdata_check.py`). Specification: `docs/stage4_confirmation_data.md`.

Every loader calls `guard.assert_confirmation_unlocked()` before it opens a file. The
builders `build_*` take explicit paths so that they can be tested on dummy files; they call
the guard as well whenever a path lies inside data/confirm/.

Rules common to the three datasets (fixed before the registration; afterwards only
mechanical repairs such as file names, encodings or column names are allowed, each recorded
as a deviation; the series selection may not change):

  target     demand per series and period on the log1p scale, as for M5, Favorita, Rossmann.
             NaN = no record. A series starts at its first record (DFF) or first sale (IRPD,
             SPR); earlier periods are no record.
  rows       series x period with a record. The first ROLL periods of the grid and of each
             series are used only for the history columns and are not rows (as in M5).
  split      70/15/15 of the period grid (as `protocol.SPLIT_RATIOS`). The SPR pandemic origin
             (D21e) is a separate dataset `spr_pandemic`: validation 2019-12-18 to 2020-03-10,
             test 2020-03-11 to 2020-04-21, later periods dropped.
  selection  from the training block only, over its last WINDOW periods: a series qualifies
             if it has demand > 0 in at least MIN_SHARE of the open periods of that window
             (no record and periods before the series start count as no demand). Qualifying
             series are taken in the order of one fixed random permutation of all series
             (seed PERM_SEED), at most CAP per stratum. SPR is stratified by market.
  columns    `base` (published-style columns, `v1` features): Store (= series index),
             calendar, the covariates, Sales_lag1 (last recorded log value before the
             period) and Sales_roll7 / Sales_roll4 (mean of the recorded log values of the
             previous 7 days / 4 weeks). Covariates in `Panel.C` are known before the period.
  closures   IRPD and SPR: closed days are detected per pharmacy / market with the rule of
             `arlrx2.panel` (training block of the split); days without any record in the
             whole file are kept as zero demand so that the rule finds them. DFF: no detection
             (weekly store totals); a store-week with a record flagged OK = 0 is no record.
"""
from __future__ import annotations

import datetime as _dt
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import guard
from .devdata import DevData
from .panel import store_closures, to_panel
from .paths import CONFIRM

SPLIT_RATIOS = (0.70, 0.15, 0.15)       # as protocol.SPLIT_RATIOS of the earlier studies
ROLL = {"D": 7, "W": 4}                 # rolling-mean column; also dropped at the start
WINDOW = {"D": 365, "W": 52}            # selection window: last periods of the training block
MIN_SHARE = 0.5                         # share of open window periods with demand > 0
PERM_SEED = 20261221
CAP = {"dff": None, "irpd": 300, "spr": 250}                      # spr: per market
ORIGINS = {"dff": (13, 26), "irpd": (42, 84), "spr": (42, 84)}     # (test, validation), as D15
DETECT = {"dff": False, "irpd": True, "spr": True, "spr_pandemic": True}
PANDEMIC = dict(val_start="2019-12-18", test_start="2020-03-11", test_periods=42)   # D21e
DATASETS = ("dff", "irpd", "spr", "spr_pandemic")

DFF_WEEK1 = _dt.date(1989, 9, 14)       # start (Thursday) of DFF week 1, manual part 8
DFF_DEALS = ("B", "C", "S")             # manual part 4, remark 4
DFF_ZERO_MOVE_MIN = 0.01                # leakage audit, docs/stage1_confirmation_data.md 4.4

# Indonesian national holidays and collective leave (cuti bersama), joint decrees (SKB) of
# the ministers of religious affairs, manpower and administrative reform: 2023 as amended in
# 2023 (Eid al-Fitr and Eid al-Adha leave), 2024 (855/2023), 2025 (1017/2024 as amended by
# 933/2025, which added 18 August). Every amendment was published before the dates concerned.
ID_HOLIDAYS = {
    2023: ("01-01 01-22 01-23 02-18 03-22 03-23 04-07 04-19 04-20 04-21 04-22 04-23 04-24 04-25 "
           "05-01 05-18 06-01 06-02 06-04 06-28 06-29 06-30 07-19 08-17 09-28 12-25 12-26"),
    2024: ("01-01 02-08 02-09 02-10 03-11 03-12 03-29 03-31 04-08 04-09 04-10 04-11 04-12 04-15 "
           "05-01 05-09 05-10 05-23 05-24 06-01 06-17 06-18 07-07 08-17 09-16 12-25 12-26"),
    2025: ("01-01 01-27 01-28 01-29 03-28 03-29 03-31 04-01 04-02 04-03 04-04 04-07 04-18 04-20 "
           "05-01 05-12 05-13 05-29 05-30 06-01 06-06 06-09 06-27 08-17 08-18 09-05 12-25 12-26"),
}
# Ramadan: from 1 Ramadan (government isbat) to the day before Eid al-Fitr (SKB above).
ID_RAMADAN = (("2023-03-23", "2023-04-21"), ("2024-03-12", "2024-04-09"), ("2025-03-01", "2025-03-30"))


@dataclass
class ConfirmData(DevData):
    info: Dict = field(default_factory=dict)


# ------------------------------------------------------------------------------ guard
def _check(*paths) -> None:
    """Call the guard if any path lies inside data/confirm/."""
    root = CONFIRM.resolve()
    if any(Path(p).resolve().is_relative_to(root) for p in paths):
        guard.assert_confirmation_unlocked()


def load(name: str) -> ConfirmData:
    guard.assert_confirmation_unlocked()
    if name == "dff":
        return build_dff(CONFIRM / "dff" / "wana_csv.zip")
    if name == "irpd":
        return build_irpd(CONFIRM / "irpd" / "irpd_v3.zip")
    if name in ("spr", "spr_pandemic"):
        return build_spr(CONFIRM / "spr" / "data.zip", pandemic=name == "spr_pandemic")
    raise ValueError(name)


# --------------------------------------------------------------------------- calendars
def us_holiday_dates(years: Sequence[int]) -> List[_dt.date]:
    """New Year, Presidents Day, Easter, Memorial Day, 4 July, Labor Day, Halloween,
    Thanksgiving, Christmas: the events of the DFF week table, at their calendar dates."""
    def nth(y, m, wd, n):
        d = _dt.date(y, m, 1)
        return d + _dt.timedelta((wd - d.weekday()) % 7 + 7 * (n - 1))

    def last(y, m, wd):
        d = _dt.date(y, m + 1, 1) - _dt.timedelta(1)
        return d - _dt.timedelta((d.weekday() - wd) % 7)

    def easter(y):          # anonymous Gregorian algorithm
        a, b, c = y % 19, y // 100, y % 100
        h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
        l_ = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
        m = (a + 11 * h + 22 * l_) // 451
        return _dt.date(y, (h + l_ - 7 * m + 114) // 31, (h + l_ - 7 * m + 114) % 31 + 1)

    out = []
    for y in years:
        out += [_dt.date(y, 1, 1), nth(y, 2, 0, 3), easter(y), last(y, 5, 0), _dt.date(y, 7, 4),
                nth(y, 9, 0, 1), _dt.date(y, 10, 31), nth(y, 11, 3, 4), _dt.date(y, 12, 25)]
    return out


def indonesian_calendar(dates: pd.DatetimeIndex) -> Dict[str, np.ndarray]:
    hol = {pd.Timestamp(f"{y}-{md}") for y, s in ID_HOLIDAYS.items() for md in s.split()}
    ram = np.zeros(len(dates))
    for a, b in ID_RAMADAN:
        ram[(dates >= a) & (dates <= b)] = 1.0
    return {"Holiday": dates.isin(hol).astype(float), "Ramadan": ram}


# ----------------------------------------------------------------------- common assembly
def _split_indices(dates: pd.DatetimeIndex, freq: str, pandemic: bool) -> Tuple[int, int, int]:
    """(first validation, first test, end) as indices of the full grid `dates`."""
    K = ROLL[freq]
    if not pandemic:
        n = len(dates) - K
        i_tr = int(n * SPLIT_RATIOS[0])
        return K + i_tr, K + i_tr + int(n * SPLIT_RATIOS[1]), len(dates)
    iv, it = dates.get_loc(pd.Timestamp(PANDEMIC["val_start"])), dates.get_loc(pd.Timestamp(PANDEMIC["test_start"]))
    end = it + PANDEMIC["test_periods"]
    if iv <= K + 1 or end > len(dates):
        raise ValueError("pandemic origin outside the data")
    return iv, it, end


def _select(Yp: np.ndarray, n_tr: int, freq: str, group, strata, cap, detect: bool) -> Tuple[np.ndarray, Dict]:
    """Columns of the selected series (in permutation order) and the selection counts."""
    w0 = max(0, n_tr - WINDOW[freq])
    closed = store_closures(Yp, group, n_tr) if detect else np.zeros(Yp.shape, bool)
    open_w = ~closed[w0:n_tr]
    with np.errstate(invalid="ignore"):
        sell = (Yp[w0:n_tr] > 0) & open_w
    n_open = open_w.sum(0)
    qual = (n_open > 0) & (sell.sum(0) >= MIN_SHARE * n_open)
    perm = np.random.default_rng(PERM_SEED).permutation(Yp.shape[1])
    keep, counts = [], {}
    for s in np.unique(strata):
        cand = perm[strata[perm] == s]
        q = cand[qual[cand]]
        take = q if cap is None else q[:cap]
        keep += list(take)
        counts[str(s)] = dict(candidates=int(len(cand)), qualified=int(len(q)), selected=int(len(take)))
    return np.array(keep, int), dict(window_periods=int(n_tr - w0), counts=counts)


def _assemble(name: str, dates: pd.DatetimeIndex, Yraw: np.ndarray, cov_fn: Callable, *, labels: Sequence,
              group: np.ndarray, strata: np.ndarray, freq: str, cap: Optional[int], interact: Optional[str],
              pandemic: bool = False, info: Optional[Dict] = None) -> ConfirmData:
    """`Yraw`: full grid x candidate series, raw demand, NaN = no record. `cov_fn(iv)` returns
    (dict name -> array T x N or T x 1, extra info) for the training block ending before `iv`."""
    K, step = ROLL[freq], (7 if freq == "W" else 1)
    detect = DETECT[name]
    iv, it, end = _split_indices(dates, freq, pandemic)
    dates, Yraw = dates[:end], Yraw[:end]
    cov, cov_info = cov_fn(iv)
    cov = {k: np.asarray(v, float)[:end] for k, v in cov.items()}

    sel, sel_info = _select(Yraw[K:], iv - K, freq, np.asarray(group), np.asarray(strata), cap, detect)
    if not len(sel):
        raise ValueError("no series qualifies")
    sel = np.sort(sel)                                   # series index follows the candidate order
    Y = Yraw[:, sel]
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.log1p(np.where(Y < 0, 0.0, Y))
    lag1 = pd.DataFrame(Z).ffill().shift(1).to_numpy()
    roll = pd.DataFrame(Z).shift(1).rolling(K, min_periods=1).mean().to_numpy()
    roll = np.where(np.isfinite(roll), roll, lag1)
    T = len(dates)
    start = np.where(np.isfinite(Z).any(0), np.argmax(np.isfinite(Z), axis=0), T)
    t_idx = np.arange(T)[:, None]
    valid = np.isfinite(Z) & (t_idx >= K) & (t_idx - start[None, :] >= K) & np.isfinite(lag1)
    t, j = np.nonzero(valid)                             # sorted by period, then series
    d = dates[t]
    f = pd.DataFrame({"Date": d, "Store": j, "store_code": np.asarray(group)[sel][j], "y": Z[t, j]})
    if freq == "D":
        f["DayOfWeek"], f["DayOfMonth"] = d.dayofweek + 1, d.day
    f["Month"] = d.month
    for k, v in cov.items():
        f[k] = v[t, sel[j]] if v.shape[1] > 1 else v[t, 0]
    f["Sales_lag1"], f[f"Sales_roll{K}"] = lag1[t, j], roll[t, j]
    f["Store"] = np.unique(f["Store"].to_numpy(), return_inverse=True)[1]
    cov_names = list(cov)
    base_names = ["Store"] + (["DayOfWeek", "DayOfMonth"] if freq == "D" else []) + ["Month"] + cov_names + \
                 ["Sales_lag1", f"Sales_roll{K}"]
    p = to_panel(f, date="Date", series="Store", target="y", covariates=cov_names, store="store_code",
                 val_start=dates[iv], test_start=dates[it], freq=freq, interact=interact, log=True, detect_closures=detect)
    rows = ((f["Date"].to_numpy("datetime64[D]").astype(np.int64) - p.t0) // step, f["Store"].to_numpy())
    kept = np.unique(j)
    D = lambda i: str(dates[i].date())  # noqa: E731
    out = dict(info or {}, **cov_info)
    out.update(name=name, freq=freq, split=dict(train=[str(p.dates()[0].date()), D(iv - 1)], validation=[D(iv), D(it - 1)],
                                                test=[D(it), D(end - 1)]),
               selection=sel_info, series=[str(labels[c]) for c in sel[kept]], covariates=cov_names, base=base_names,
               interact=interact, rows=int(len(f)), closed_rows=int(p.closed[rows].sum()),
               origins=None if pandemic else ORIGINS[name.split("_")[0]])
    return ConfirmData(name, p, rows, f[base_names].to_numpy(np.float32), base_names, out)


# ------------------------------------------------------------------------------- DFF
def build_dff(wana_zip) -> ConfirmData:
    """Dominick's Analgesics, weekly store totals over UPCs (manual parts 4, 5 and 8).

    Movement file columns (manual): upc, store, week, move, qty, price, sale, ok (the CSV
    adds price_hex, profit_hex; names are matched case-insensitively). A store-week is no
    record if it has no row or any row with ok != 1 ("we do not use flagged data"); its demand
    is the sum of `move`. Covariates per store-week, over rows with ok = 1 and price > 0:
    DealShare = share of rows with a deal code B, C or S; PriceIndex = mean of
    log(unit price / the UPC's median unit price over the training block), unit price =
    price / qty. Holiday = the week (Thursday to Wednesday) contains a US holiday of the DFF
    week table. Leakage audit (stage 1 rule 4.4): if fewer than 1 % of the training-block rows
    with ok = 1 and price > 0 have move = 0, rows exist only when something sold, and both
    covariates enter lagged one week (DealShare_lag1, PriceIndex_lag1); otherwise same week
    (prices are set by the chain for the next week, manual part 4 remark 3).
    """
    _check(wana_zip)
    need = ("upc", "store", "week", "move", "qty", "price", "sale", "ok")
    with zipfile.ZipFile(wana_zip) as z:
        member = [n for n in z.namelist() if n.lower().rstrip("/").endswith("wana.csv")]
        if len(member) != 1:
            raise FileNotFoundError("wana.csv not found once in the archive")
        parts = []
        with z.open(member[0]) as fh:
            for ch in pd.read_csv(fh, usecols=lambda c: c.strip().lower() in need, dtype=str, chunksize=1_000_000):
                ch.columns = [c.strip().lower() for c in ch.columns]
                num = lambda c: pd.to_numeric(ch[c], errors="coerce")  # noqa: E731
                parts.append(pd.DataFrame({
                    "upc": num("upc").astype("int64"), "store": num("store").astype("int32"), "week": num("week").astype("int32"),
                    "move": num("move").astype("float64"), "qty": num("qty").fillna(1).clip(lower=1).astype("float64"),
                    "price": num("price").astype("float64"), "ok": (num("ok") == 1),
                    "deal": ch["sale"].fillna("").str.strip().str.upper().isin(DFF_DEALS),
                    "other_code": ~ch["sale"].fillna("").str.strip().str.upper().isin(DFF_DEALS + ("",))}))
    r = pd.concat(parts, ignore_index=True)
    w0, w1 = int(r.week.min()), int(r.week.max())
    stores = np.sort(r.store.unique())
    T, N = w1 - w0 + 1, len(stores)
    dates = pd.DatetimeIndex([pd.Timestamp(DFF_WEEK1 + _dt.timedelta(7 * (w - 1))) for w in range(w0, w1 + 1)])
    ti, si = (r.week - w0).to_numpy(), np.searchsorted(stores, r.store.to_numpy())

    def grid(values, how="sum"):
        g = pd.DataFrame({"t": ti, "s": si, "v": values}).groupby(["t", "s"])["v"].agg(how)
        a = np.full((T, N), np.nan)
        a[g.index.get_level_values(0), g.index.get_level_values(1)] = g.to_numpy()
        return a

    n_rows = grid(np.ones(len(r)))
    n_bad = grid((~r.ok).to_numpy(float))
    move = grid(np.where(r.ok, r.move.fillna(0).to_numpy(), 0.0))
    Y = np.where((n_rows > 0) & (n_bad == 0), np.clip(move, 0, None), np.nan)
    hol_weeks = {(d - DFF_WEEK1).days // 7 + 1 for d in us_holiday_dates(range(dates[0].year, dates[-1].year + 1))}
    holiday = np.isin(np.arange(w0, w1 + 1), list(hol_weeks)).astype(float)[:, None]
    priced = (r.ok & (r.price > 0)).to_numpy()
    unit = (r.price / r.qty).to_numpy()

    def cov_fn(iv):
        train = priced & (ti < iv)
        ref = pd.Series(unit[train]).groupby(r.upc.to_numpy()[train]).median()
        refv = r.upc.map(ref).to_numpy(float)
        ok_idx = priced & np.isfinite(refv) & (refv > 0) & (unit > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            pidx = np.where(ok_idx, np.log(unit / refv), 0.0)
        n_p = np.nan_to_num(grid(priced.astype(float)))
        deal = np.nan_to_num(grid((priced & r.deal.to_numpy()).astype(float)))
        pi_n = np.nan_to_num(grid(ok_idx.astype(float)))
        pi_s = np.nan_to_num(grid(pidx))
        with np.errstate(invalid="ignore", divide="ignore"):
            share, index = np.where(n_p > 0, deal / n_p, 0.0), np.where(pi_n > 0, pi_s / pi_n, 0.0)
        zero_share = float(np.mean(r.move.to_numpy()[train] == 0)) if train.any() else float("nan")
        same_week = bool(zero_share >= DFF_ZERO_MOVE_MIN)
        if same_week:
            c = {"Holiday": holiday, "DealShare": share, "PriceIndex": index}
        else:
            lag = lambda a: np.vstack([np.zeros((1, a.shape[1])), a[:-1]])  # noqa: E731
            c = {"Holiday": holiday, "DealShare_lag1": lag(share), "PriceIndex_lag1": lag(index)}
        return c, dict(audit=dict(zero_move_share_train=zero_share, threshold=DFF_ZERO_MOVE_MIN,
                                  covariates_same_week=same_week))

    info = dict(source="wana.csv", rows_read=int(len(r)), rows_flagged=int((~r.ok).sum()),
                store_weeks_flagged=int(np.nansum(n_bad > 0)), other_sale_codes=int(r.other_code.sum()),
                weeks=[w0, w1])
    return _assemble("dff", dates, Y, cov_fn, labels=stores, group=np.arange(N), strata=np.zeros(N, int), freq="W",
                     cap=CAP["dff"], interact=None, info=info)


# ------------------------------------------------------------------------------ IRPD
def _id_number(s: pd.Series) -> pd.Series:
    """Indonesian number format (dot thousands, comma decimal), as in generate_processed.py."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(t, errors="coerce")


def build_irpd(irpd_zip) -> ConfirmData:
    """IRPD v3, processed sales file (README: one pharmacy, 2023-01-02 to 2025-12-31).

    Series = DrugCode x Unit (quantities are in each product's own selling unit; a product
    sold in two units gives two series, so that units are never added). Daily demand = sum of
    Quantity over the sales lines of the day with Quantity > 0. Days on the grid without any
    sales line in the file (README: 1 January, Eid al-Fitr, 9-10 October 2025) are kept as zero
    and found by the closure rule. Covariates: Indonesian national holidays and collective
    leave (Holiday) and Ramadan, both fixed in advance by the government. Same-day price,
    discount and stock are not used (they exist only when something sold; stock balances of
    two storage locations are interleaved, README). The EDA folder is never opened.
    """
    _check(irpd_zip)
    with zipfile.ZipFile(irpd_zip) as z:
        member = [n for n in z.namelist() if n.endswith("processed_dataset/sales_processed.csv") and "EDA" not in n]
        if len(member) != 1:
            raise FileNotFoundError("processed_dataset/sales_processed.csv not found once in the archive")
        with z.open(member[0]) as fh:
            s = pd.read_csv(fh, usecols=["Date", "DrugCode", "Unit", "Quantity"], dtype=str)
    s["Date"] = pd.to_datetime(s["Date"], format="%Y-%m-%d", errors="coerce")
    s["Quantity"] = _id_number(s["Quantity"])
    s = s.dropna(subset=["Date", "Quantity"])
    key = s["DrugCode"].fillna("").str.strip() + "|" + s["Unit"].fillna("").str.strip()
    dates = pd.date_range(s["Date"].min(), s["Date"].max(), freq="D")
    pos = s["Quantity"] > 0
    g = pd.DataFrame({"t": dates.get_indexer(s["Date"][pos]), "k": key[pos].to_numpy(),
                      "q": s["Quantity"][pos].to_numpy()}).groupby(["k", "t"])["q"].sum()
    labels = np.array(sorted(g.index.get_level_values(0).unique()))
    T, N = len(dates), len(labels)
    Y = np.zeros((T, N))
    col = np.searchsorted(labels, g.index.get_level_values(0))
    Y[g.index.get_level_values(1), col] = g.to_numpy()
    first = np.argmax(Y > 0, axis=0)
    Y[np.arange(T)[:, None] < first[None, :]] = np.nan
    cal = indonesian_calendar(dates)
    cov = {k: v[:, None] for k, v in cal.items()}
    info = dict(source=member[0], lines_read=int(len(s)), lines_nonpositive=int((~pos).sum()),
                days_without_lines=int(T - s["Date"].dt.normalize().nunique()))
    return _assemble("irpd", dates, Y, lambda iv: (cov, {}), labels=labels, group=np.zeros(N, int),
                     strata=np.zeros(N, int), freq="D", cap=CAP["irpd"], interact="Holiday", info=info)


# ------------------------------------------------------------------------------- SPR
SPR_FILE = re.compile(r"Market\s*(\d+)/([^/]+)_(\d+)\.csv$", re.IGNORECASE)


def build_spr(data_zip, pandemic: bool = False) -> ConfirmData:
    """SPR: one CSV per product in Market folders (README). Columns Date, Quantity,
    UnitValue, OnPromotion, ProductCost, Holiday (names matched case-insensitively). Series =
    market x barcode, stratum = market. Covariates: Holiday (exogenous, per market: 1 if any
    product file of the market marks the date), Promo_lag1 = OnPromotion of the previous day
    and Price_lag1 = log(UnitValue of the previous day / the series' median UnitValue over the
    training block). Same-day OnPromotion, UnitValue and ProductCost are not used: they are
    forced or forward-filled on days without sales (README). ProductCost is not used.
    """
    _check(data_zip)
    frames, labels, markets, cats = [], [], [], []
    with zipfile.ZipFile(data_zip) as z:
        names = sorted(n for n in z.namelist() if SPR_FILE.search(n))
        if not names:
            raise FileNotFoundError("no Market*/<barcode>_<category>.csv member in the archive")
        for n in names:
            m = SPR_FILE.search(n)
            with z.open(n) as fh:
                d = pd.read_csv(fh)
            d.columns = [c.strip().lower() for c in d.columns]
            frames.append(d[["date", "quantity", "unitvalue", "onpromotion", "holiday"]])
            labels.append(f"M{int(m.group(1))}_{m.group(2)}")
            markets.append(int(m.group(1)))
            cats.append(m.group(3))
    order = np.argsort(labels, kind="stable")
    frames = [frames[i] for i in order]
    labels, markets, cats = np.array(labels)[order], np.array(markets)[order], np.array(cats)[order]
    for d in frames:
        d["date"] = pd.to_datetime(d["date"], format="%Y-%m-%d")
    dates = pd.date_range(min(d["date"].min() for d in frames), max(d["date"].max() for d in frames), freq="D")
    T, N = len(dates), len(frames)
    Y, promo, price = (np.full((T, N), np.nan) for _ in range(3))
    mk = np.unique(markets)
    hol = np.zeros((T, len(mk)))
    for c, d in enumerate(frames):
        i = dates.get_indexer(d["date"])
        Y[i, c] = pd.to_numeric(d["quantity"], errors="coerce").clip(lower=0).to_numpy()
        promo[i, c] = pd.to_numeric(d["onpromotion"], errors="coerce").to_numpy()
        price[i, c] = pd.to_numeric(d["unitvalue"], errors="coerce").to_numpy()
        h = np.searchsorted(mk, markets[c])
        hol[i, h] = np.maximum(hol[i, h], pd.to_numeric(d["holiday"], errors="coerce").fillna(0).to_numpy())
    holiday = hol[:, np.searchsorted(mk, markets)]
    lag = lambda a: np.vstack([np.full((1, a.shape[1]), np.nan), a[:-1]])  # noqa: E731

    def cov_fn(iv):
        with np.errstate(divide="ignore", invalid="ignore"):
            tr = np.where(np.isfinite(price[:iv]) & (price[:iv] > 0), price[:iv], np.nan)
            ref = np.full(N, np.nan)
            have = np.isfinite(tr).any(0)
            ref[have] = np.nanmedian(tr[:, have], axis=0)
            rel = np.log(price / ref[None, :])
        rel = np.where(np.isfinite(rel), rel, np.nan)
        return {"Holiday": holiday, "Promo_lag1": np.nan_to_num(lag(promo)),
                "Price_lag1": np.nan_to_num(lag(rel))}, {}

    info = dict(source="data.zip", files=int(N), markets=[int(m) for m in mk],
                categories={str(k): int(v) for k, v in zip(*np.unique(cats, return_counts=True))})
    return _assemble("spr_pandemic" if pandemic else "spr", dates, Y, cov_fn, labels=labels,
                     group=np.searchsorted(mk, markets), strata=markets, freq="D", cap=CAP["spr"],
                     interact="Holiday", pandemic=pandemic, info=info)


__all__ = ["ConfirmData", "DATASETS", "ORIGINS", "DETECT", "load", "build_dff", "build_irpd", "build_spr",
           "indonesian_calendar", "us_holiday_dates"]
