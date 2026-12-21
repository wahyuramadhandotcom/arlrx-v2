"""Pseudo-confirmation data for step 6d (decision D27): development data passed through the
registered assembler of the confirmation data. Exploratory only.

Nothing here reads data/confirm/. The datasets carry the names of the confirmation datasets so
that every rule of the registered code that depends on the name runs as it will run on the
confirmation data (no ETS on 'dff', origins of 13/26 weeks, closure re-detection on 'irpd' and
'spr', the dated origin of 'spr_pandemic', Holm over nine tests). They are NOT the confirmation
data:

    dff           M5, weekly (Thursday to Wednesday, as DFF), store x department totals
    irpd          M5, one store (fixed random choice), item level, daily
    spr           Favorita, two stores of one city (fixed random choice), item level, daily
    spr_pandemic  the same two stores; the dates of D21e moved back six years

Cut: every dataset ends on the day before the first validation day of the primary split of
Stage 3 (M5 2014-10-20, Favorita 2016-03-29; checked against the stored Stage 3 jobs). All
validation and test blocks of Stage 3 (primary split and the four origins) lie after that day,
so the pseudo data hold only periods that were training data in Stage 3. On the cut data the
registered rules apply unchanged (`confirmdata._assemble`): 70/15/15 split of the period grid,
four rolling origins, selection from the training block (MIN_SHARE, WINDOW, CAP), history
columns, closure detection.

Covariates follow the builders of the confirmation data where the development data allow:
    dff   Holiday (`confirmdata.us_holiday_dates`), DealShare and PriceIndex from the M5 shelf
          prices with the formulas of `build_dff` (a "deal" is a unit price below
          DEAL_FRACTION of the item's training-block median, because M5 has no deal codes),
          the leakage audit of `build_dff` decides same week or lagged.
    irpd  Holiday (US holiday dates) and the SNAP days of the store's state in the place of
          Ramadan (a calendar period fixed in advance by a government).
    spr   Holiday per store (national, provincial and city holidays of Favorita's holiday
          file, types Holiday, Transfer, Additional, Bridge, not transferred) and Promo_lag1
          (onpromotion of the previous day; Favorita has a line only when something sold, the
          same problem as SPR). Favorita has no prices, so there is no Price_lag1.
"""
from __future__ import annotations

import contextlib
import warnings
import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from arlrx2 import confirmdata as CD                                     # noqa: E402
from arlrx2.paths import RAW, RESULTS                                    # noqa: E402

SEED = 20261221                                   # store choices (same seed as the selection)
CUT = {"m5": "2014-10-20", "favorita": "2016-03-29"}  # first validation day of Stage 3: dropped
SHIFT_YEARS = 6                                   # spr_pandemic: D21e dates moved back
DEAL_FRACTION = 0.95
FAV_TYPES = ("Holiday", "Transfer", "Additional", "Bridge")
SOURCE = {"dff": "M5, weekly store x department totals", "irpd": "M5, one store, items, daily",
          "spr": "Favorita, two stores of one city, items, daily",
          "spr_pandemic": "Favorita, the stores of spr, dated origin of D21e moved back six years"}
QUICK_CAP = {"dff": None, "irpd": 20, "spr": 10}  # code tests only
LINES_CACHE = RESULTS / "cache_pseudo6d_lines"    # Favorita lines of the two stores, shared by checks and run (git-ignored)
NOTE = "PSEUDO-CONFIRMATION DATA built from the development data for step 6d (D27); exploratory, not the confirmation data"


# ------------------------------------------------------------------------------- common
def stage3_cut(source: str) -> Optional[str]:
    """First validation day of the primary split in the stored Stage 3 jobs (None if absent)."""
    f = RESULTS / "stage3" / "ablation" / "jobs" / source / "primary" / "none__lightgbm__v2__direct.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        return json.loads(str(z["meta"]))["dates"]["validation"][0]


def pandemic_dates() -> Dict:
    p = CD.PANDEMIC
    back = lambda d: str((pd.Timestamp(d) - pd.DateOffset(years=SHIFT_YEARS)).date())  # noqa: E731
    return dict(val_start=back(p["val_start"]), test_start=back(p["test_start"]), test_periods=p["test_periods"])


@contextlib.contextmanager
def moved_pandemic():
    """The dated origin of D21e moved back six years, only while spr_pandemic is assembled."""
    old = dict(CD.PANDEMIC)
    CD.PANDEMIC.update(pandemic_dates())
    try:
        yield
    finally:
        CD.PANDEMIC.clear()
        CD.PANDEMIC.update(old)


def raw_files() -> Dict[str, Dict]:
    fs = [RAW / "m5" / f for f in ("calendar.csv", "sales_train_evaluation.csv", "sell_prices.csv")] + \
         [RAW / "favorita" / f for f in ("train.csv", "stores.csv", "transactions.csv", "holidays_events.csv")]
    return {f"{f.parent.name}/{f.name}": dict(bytes=f.stat().st_size) for f in fs if f.exists()}


def code_digest() -> str:
    h = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    h.update((ROOT / "src" / "arlrx2" / "confirmdata.py").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


# ----------------------------------------------------------------------------------- M5
def m5_calendar() -> pd.DataFrame:
    cal = pd.read_csv(RAW / "m5" / "calendar.csv", parse_dates=["date"])
    return cal[cal.date < pd.Timestamp(CUT["m5"])].reset_index(drop=True)


def m5_sales(cal: pd.DataFrame, store: Optional[str] = None) -> pd.DataFrame:
    days = list(cal.d)
    df = pd.read_csv(RAW / "m5" / "sales_train_evaluation.csv", usecols=["item_id", "dept_id", "store_id", "state_id"] + days,
                     dtype={**{d: np.int16 for d in days}, "item_id": str, "dept_id": str, "store_id": str, "state_id": str})
    if store is not None:
        df = df[df.store_id == store]
    return df.sort_values(["store_id", "item_id"]).reset_index(drop=True)


def m5_stores() -> list:
    return sorted(pd.read_csv(RAW / "m5" / "sales_train_evaluation.csv", usecols=["store_id"]).store_id.unique())


def build_dff_m5(cap=CD.CAP["dff"]) -> CD.ConfirmData:
    cal = m5_calendar()
    sales = m5_sales(cal)
    days = cal.date
    first = days[days.dt.dayofweek == 3].iloc[0]                         # first Thursday
    n_w = int((days.iloc[-1] - first).days + 1) // 7                     # complete weeks only
    dates = pd.date_range(first, periods=n_w, freq="7D")
    i0 = int(np.flatnonzero(days == first)[0])
    sl = slice(i0, i0 + 7 * n_w)
    wm = cal.wm_yr_wk.to_numpy()[sl]
    wm_codes, wm_idx = np.unique(wm, return_inverse=True)
    prices = pd.read_csv(RAW / "m5" / "sell_prices.csv", dtype={"store_id": str, "item_id": str, "wm_yr_wk": np.int32,
                                                                "sell_price": np.float64})
    prices = prices[prices.wm_yr_wk.isin(wm_codes)]
    labels = sorted({f"{s}|{d}" for s, d in zip(sales.store_id, sales.dept_id)})
    lab_idx = {k: i for i, k in enumerate(labels)}
    unit, move, ser = [], [], []
    for store, s in sales.groupby("store_id", sort=True):
        X = s[list(cal.d)].to_numpy(np.float64)[:, sl]
        move.append(X.reshape(len(s), n_w, 7).sum(2))
        P = prices[prices.store_id == store].pivot(index="item_id", columns="wm_yr_wk", values="sell_price")
        P = P.reindex(index=s.item_id.to_numpy(), columns=wm_codes).to_numpy(np.float64)[:, wm_idx]
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            unit.append(np.nanmean(P.reshape(len(s), n_w, 7), axis=2))
        ser.append(np.array([lab_idx[f"{store}|{d}"] for d in s.dept_id]))
    unit, move, ser = np.vstack(unit), np.vstack(move), np.concatenate(ser)  # item x week
    N = len(labels)

    def by_series(a):                                                     # item x week -> week x series
        out = np.zeros((N, a.shape[1]))
        np.add.at(out, ser, a)
        return out.T

    Y = by_series(move)
    hol_days = set(CD.us_holiday_dates(range(dates[0].year, dates[-1].year + 2)))
    holiday = np.array([any((d + pd.Timedelta(days=k)).date() in hol_days for k in range(7)) for d in dates], float)[:, None]
    priced = np.isfinite(unit) & (unit > 0)

    def cov_fn(iv):
        train = priced[:, :iv]
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = np.nanmedian(np.where(train, unit[:, :iv], np.nan), axis=1)
            ok = priced & np.isfinite(ref)[:, None] & (ref > 0)[:, None]
            pidx = np.where(ok, np.log(unit / ref[:, None]), 0.0)
            deal = ok & (unit < DEAL_FRACTION * ref[:, None])
        n_p, n_deal, pi_n, pi_s = (by_series(x.astype(float)) for x in (priced, deal, ok, pidx))
        with np.errstate(invalid="ignore", divide="ignore"):
            share, index = np.where(n_p > 0, n_deal / n_p, 0.0), np.where(pi_n > 0, pi_s / pi_n, 0.0)
        zero_share = float(np.mean(move[:, :iv][train] == 0)) if train.any() else float("nan")
        same_week = bool(zero_share >= CD.DFF_ZERO_MOVE_MIN)
        if same_week:
            c = {"Holiday": holiday, "DealShare": share, "PriceIndex": index}
        else:
            lag = lambda a: np.vstack([np.zeros((1, a.shape[1])), a[:-1]])  # noqa: E731
            c = {"Holiday": holiday, "DealShare_lag1": lag(share), "PriceIndex_lag1": lag(index)}
        return c, dict(audit=dict(zero_move_share_train=zero_share, threshold=CD.DFF_ZERO_MOVE_MIN, covariates_same_week=same_week))

    info = dict(pseudo=dict(note=NOTE, source=SOURCE["dff"], cut=CUT["m5"], weeks="Thursday to Wednesday", items=int(len(sales)),
                            deal_fraction=DEAL_FRACTION))
    return CD._assemble("dff", dates, Y, cov_fn, labels=np.array(labels), group=np.arange(N), strata=np.zeros(N, int), freq="W",
                        cap=cap, interact=None, info=info)


def build_irpd_m5(cap=CD.CAP["irpd"]) -> CD.ConfirmData:
    stores = m5_stores()
    store = stores[int(np.random.default_rng(SEED).permutation(len(stores))[0])]
    cal = m5_calendar()
    s = m5_sales(cal, store)
    Y = s[list(cal.d)].to_numpy(np.float64).T                            # day x item
    sold = (Y > 0).any(0)
    Y, labels = Y[:, sold], s.item_id.to_numpy()[sold]
    first = np.argmax(Y > 0, axis=0)
    Y[np.arange(len(Y))[:, None] < first[None, :]] = np.nan              # a series starts at its first sale
    dates = pd.DatetimeIndex(cal.date)
    hol = set(CD.us_holiday_dates(range(dates[0].year, dates[-1].year + 1)))
    state = s.state_id.iloc[0]
    cov = {"Holiday": np.array([d.date() in hol for d in dates], float)[:, None],
           "SNAP": cal[f"snap_{state}"].to_numpy(float)[:, None]}
    N = Y.shape[1]
    info = dict(pseudo=dict(note=NOTE, source=SOURCE["irpd"], cut=CUT["m5"], store=store, state=state, items_sold=int(N),
                            ramadan_replaced_by=f"snap_{state}"))
    return CD._assemble("irpd", dates, Y, lambda iv: (cov, {}), labels=labels, group=np.zeros(N, int), strata=np.zeros(N, int),
                        freq="D", cap=cap, interact="Holiday", info=info)


# ----------------------------------------------------------------------------- Favorita
def favorita_stores() -> Dict:
    """Two stores of one city, open from the first month to the last month before the cut: the
    first store of a fixed random permutation that has a later store of the same city in it."""
    st = pd.read_csv(RAW / "favorita" / "stores.csv").set_index("store_nbr")
    tr = pd.read_csv(RAW / "favorita" / "transactions.csv", parse_dates=["date"])
    tr = tr[tr.date < pd.Timestamp(CUT["favorita"])]
    a = set(tr[tr.date < tr.date.min() + pd.Timedelta(days=31)].store_nbr)
    b = set(tr[tr.date > tr.date.max() - pd.Timedelta(days=31)].store_nbr)
    ok = sorted(a & b)
    order = [ok[i] for i in np.random.default_rng(SEED).permutation(len(ok))]
    for i, s in enumerate(order):
        mates = [x for x in order[i + 1:] if st.city[x] == st.city[s]]
        if mates:
            pair = sorted((int(s), int(mates[0])))
            return dict(stores=pair, city=str(st.city[s]), state=str(st.state[s]), eligible=len(ok))
    raise ValueError("no two eligible stores in one city")


def favorita_lines(stores, cache: Path) -> pd.DataFrame:
    """Sales lines of the two stores before the cut (train.csv is sorted by date)."""
    f = cache / f"favorita_lines_{'_'.join(map(str, stores))}_{CUT['favorita']}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    parts = []
    for ch in pd.read_csv(RAW / "favorita" / "train.csv", usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
                          dtype={"date": str, "store_nbr": np.int16, "item_nbr": np.int64, "unit_sales": np.float64,
                                 "onpromotion": str}, chunksize=5_000_000):
        parts.append(ch[ch.store_nbr.isin(stores) & (ch.date < CUT["favorita"])])
        if ch.date.iloc[0] >= CUT["favorita"]:
            break
    lines = pd.concat(parts, ignore_index=True)
    lines["promo"] = lines.onpromotion.fillna("").str.strip().str.lower().eq("true")
    lines = lines.drop(columns="onpromotion")
    cache.mkdir(parents=True, exist_ok=True)
    lines.to_pickle(f)
    return lines


def build_spr_favorita(cache: Path, pandemic: bool = False, cap=CD.CAP["spr"]) -> CD.ConfirmData:
    ch = favorita_stores()
    lines = favorita_lines(ch["stores"], LINES_CACHE)
    d = pd.to_datetime(lines.date, format="%Y-%m-%d")
    dates = pd.date_range(d.min(), pd.Timestamp(CUT["favorita"]) - pd.Timedelta(days=1), freq="D")
    key = lines.store_nbr.astype(str).radd("S") + "_" + lines.item_nbr.astype(str)
    q = lines.unit_sales.clip(lower=0).to_numpy()
    labels = np.array(sorted(key[q > 0].unique()))                          # items with a sale before the cut
    col = pd.Index(labels).get_indexer(key)
    t = dates.get_indexer(d)
    m = col >= 0
    T, N = len(dates), len(labels)
    Y = np.zeros((T, N))
    np.add.at(Y, (t[m], col[m]), q[m])                                    # a day without lines is zero demand
    promo = np.zeros((T, N))
    pm = m & lines.promo.to_numpy()
    promo[t[pm], col[pm]] = 1.0
    first = np.argmax(Y > 0, axis=0)
    Y[np.arange(T)[:, None] < first[None, :]] = np.nan                    # a series starts at its first sale
    markets = np.array([int(x.split("_")[0][1:]) for x in labels])
    mk = np.unique(markets)
    st = pd.read_csv(RAW / "favorita" / "stores.csv").set_index("store_nbr")
    h = pd.read_csv(RAW / "favorita" / "holidays_events.csv", parse_dates=["date"])
    h = h[h.type.isin(FAV_TYPES) & ~h.transferred.astype(str).str.lower().eq("true")]
    hol_m = np.zeros((T, len(mk)))
    for i, s in enumerate(mk):
        sel = (h.locale == "National") | ((h.locale == "Regional") & (h.locale_name == st.state[s])) | \
              ((h.locale == "Local") & (h.locale_name == st.city[s]))
        hol_m[:, i] = dates.isin(h.date[sel]).astype(float)
    holiday = hol_m[:, np.searchsorted(mk, markets)]
    lag = lambda a: np.vstack([np.full((1, a.shape[1]), np.nan), a[:-1]])  # noqa: E731

    def cov_fn(iv):
        return {"Holiday": holiday, "Promo_lag1": np.nan_to_num(lag(promo))}, {}

    info = dict(pseudo=dict(note=NOTE, source=SOURCE["spr_pandemic" if pandemic else "spr"], cut=CUT["favorita"], **ch,
                            lines=int(len(lines)), price_lag1="not available (Favorita has no prices)",
                            **(dict(dated_origin=pandemic_dates()) if pandemic else {})))
    args = dict(labels=labels, group=np.searchsorted(mk, markets), strata=markets, freq="D", cap=cap, interact="Holiday", info=info)
    if not pandemic:
        return CD._assemble("spr", dates, Y, cov_fn, **args)
    with moved_pandemic():
        return CD._assemble("spr_pandemic", dates, Y, cov_fn, pandemic=True, **args)


# ------------------------------------------------------------------------------- loader
def build(name: str, cache: Path, quick: bool = False) -> CD.ConfirmData:
    caps = QUICK_CAP if quick else CD.CAP
    if name == "dff":
        return build_dff_m5(caps["dff"])
    if name == "irpd":
        return build_irpd_m5(caps["irpd"])
    if name in ("spr", "spr_pandemic"):
        return build_spr_favorita(cache, pandemic=name == "spr_pandemic", cap=caps["spr"])
    raise ValueError(name)


def load(name: str, cache: Path, quick: bool = False) -> CD.ConfirmData:
    """Built once and kept in `cache` (git-ignored) until this file, confirmdata.py, the caps,
    the cut or the raw files change."""
    key = hashlib.sha256(json.dumps(dict(code=code_digest(), quick=quick, cut=CUT, cap=QUICK_CAP if quick else CD.CAP,
                                         rule=[CD.MIN_SHARE, CD.WINDOW, CD.PERM_SEED], raw=raw_files()),
                                    sort_keys=True, default=str).encode()).hexdigest()[:16]
    f = Path(cache) / f"{name}_{key}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    d = build(name, Path(cache), quick)
    d.info["pseudo"]["cache_key"] = key
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(d, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(f)
    return d


__all__ = ["CUT", "NOTE", "SOURCE", "build", "favorita_stores", "load", "pandemic_dates", "stage3_cut"]
