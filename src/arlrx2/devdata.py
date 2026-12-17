"""Development datasets as `Panel` objects (decision D1: development data only).

The builders are those of the earlier study (repository `signal-aware-gating`, tag
`results-v1`, with its AR-LRX submodule), imported unchanged so that rows, splits and base
features are identical to the published ones. The folder is looked for in this order:
environment variable ARLRX_EARLIER, `external/signal-aware-gating`, and the sibling folder
`../../signal-aware-gating-q1/signal-aware-gating`. Raw data are read from this
repository's `data/raw/` (same SHA-256 manifests). Confirmation data are never touched here.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from .panel import Panel, to_panel
from .paths import RAW, ROOT

PHARMA = ("M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06")
DATASETS = ("m5", "favorita", "rossmann", "pharma_daily", "pharma_weekly")


@dataclass
class DevData:
    name: str
    panel: Panel
    rows: tuple            # (t, u) of every row of the published dataset, in its order
    base: np.ndarray       # published feature columns (v1 features), n x q
    base_names: List[str]


def earlier_repo() -> Path:
    cand = [os.environ.get("ARLRX_EARLIER"), ROOT / "external" / "signal-aware-gating",
            ROOT.parents[1] / "signal-aware-gating-q1" / "signal-aware-gating"]
    for c in cand:
        if c and (Path(c) / "src" / "sag").is_dir():
            return Path(c)
    raise FileNotFoundError("earlier study repository (signal-aware-gating) not found; set ARLRX_EARLIER")


def _protocol():
    p = str(earlier_repo() / "src")
    if p not in sys.path:
        sys.path.insert(0, p)
    from sag.trace import P
    return P


def _finish(name, ds, covariates, interact, store, detect=True) -> DevData:
    f = ds.frame
    va, te = f[ds.date_col].iloc[ds.i_train_end], f[ds.date_col].iloc[ds.i_val_end]
    p = to_panel(f, date=ds.date_col, series="Store", target=ds.target_col, covariates=covariates, store=store,
                 val_start=va, test_start=te, interact=interact, detect_closures=detect)
    t = f[ds.date_col].to_numpy("datetime64[D]").astype(np.int64) - p.t0
    u = np.searchsorted(p.ids, f["Store"].to_numpy())
    return DevData(name, p, (t, u), f[ds.feature_names].to_numpy(np.float32), list(ds.feature_names))


def load(name: str) -> DevData:
    P = _protocol()
    if name == "m5":
        from sag.m5 import build_m5_dataset, build_m5_frame
        ds = build_m5_dataset(build_m5_frame(RAW / "m5"))
        cov = ["Promo", "Event_Cultural", "Event_National", "Event_Religious", "Event_Sporting", "Price_mean"]
        return _finish(name, ds, cov, "Promo", "store_code")
    if name == "favorita":
        from sag.favorita import build_favorita_dataset, build_favorita_frame
        ds, _ = build_favorita_dataset(build_favorita_frame(RAW / "favorita")[0])
        ds.frame["Promo_lag1_log"] = np.log1p(ds.frame["Promo_lag1"])
        return _finish(name, ds, ["Promo", "Payday", "Promo_lag1_log"], "Promo", "store_code")
    if name == "rossmann":
        fr = P.build_rossmann_frame(RAW / "rossmann" / "train.csv", RAW / "rossmann" / "store.csv")
        ds = P.build_rossmann_dataset(fr, "V3_sales_lagged")
        cov = ["Promo", "SchoolHoliday", "StateHoliday_a", "StateHoliday_b", "StateHoliday_c", "IsPromo2Active"]
        return _finish(name, ds, cov, "Promo", "Store", detect=False)     # closed days already absent
    if name in ("pharma_daily", "pharma_weekly"):
        return _pharma(name)
    raise ValueError(name)


def _pharma(name: str) -> DevData:
    """Eight products as one panel, each divided by its training-block SD (no log, as in
    AR-LRX). The split is taken on the dates of the file (70/15/15)."""
    P = _protocol()
    w = name.endswith("weekly")
    df = pd.read_csv(RAW / "pharma-sales" / ("salesweekly.csv" if w else "salesdaily.csv"))
    d = pd.to_datetime(df["datum"], format="mixed")
    i_tr, i_va = P.chrono_split_bounds(len(df), P.SPLIT_RATIOS)
    sd = df.loc[: i_tr - 1, list(PHARMA)].std()
    long = pd.concat([pd.DataFrame({"Date": d, "Store": k, "y": df[c] / sd[c], "Month": d.dt.month,
                                    "DayOfWeek": d.dt.dayofweek + 1}) for k, c in enumerate(PHARMA)], ignore_index=True)
    long = long.sort_values(["Date", "Store"]).reset_index(drop=True)
    p = to_panel(long, date="Date", series="Store", target="y", covariates=[], store="Store", val_start=d[i_tr],
                 test_start=d[i_va], freq="W" if w else "D", log=False, detect_closures=False)
    t = (long["Date"].to_numpy("datetime64[D]").astype(np.int64) - p.t0) // (7 if w else 1)
    names = ["Store", "Month"] + ([] if w else ["DayOfWeek"])
    return DevData(name, p, (t, long["Store"].to_numpy()), long[names].to_numpy(np.float32), names)
