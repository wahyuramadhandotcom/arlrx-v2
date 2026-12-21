"""Code checks of the confirmation-data builders (decision D24), on dummy files only.

The dummy archives copy the documented layout of the real ones (Dominick's manual, IRPD
README and processing script, SPR README); their values are random. No file under
data/confirm/ is opened: the two guard checks expect the guard to refuse before any file is
touched, and `zipfile.ZipFile` is replaced by a trap while they run.

    python tools/s4_00_confirmdata_check.py            # writes results/stage4/confirmdata_check_<os>.json
"""
from __future__ import annotations

import io
import json
import os
import platform
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arlrx2 import confirmdata as CD          # noqa: E402
from arlrx2 import guard                      # noqa: E402
from arlrx2.paths import CONFIRM, RESULTS     # noqa: E402

RESULTS_FILE = RESULTS / "stage4" / f"confirmdata_check_{platform.system().lower()}.json"
CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


# ------------------------------------------------------------------------ dummy files
def dummy_dff(folder: Path, zero_rows: bool, seed: int = 1) -> Path:
    """Stores 2 and 5 complete (weeks 1-160), store 8 opens at week 120, store 9 sells in few
    weeks; four UPCs; store 5 has one flagged row in week 50. Header as the Kilts CSV files."""
    rng = np.random.default_rng(seed)
    rows = []
    for store, first in ((2, 1), (5, 1), (8, 120), (9, 1)):
        for week in range(first, 161):
            idle = store == 9 and rng.random() < 0.8                 # store 9 sells in about 20 % of weeks
            for upc in (101, 102, 103, 104):
                move = 0 if idle else int(rng.poisson(6))
                if move == 0 and not zero_rows and store != 9:
                    move = 1
                if store == 9 and move == 0 and not zero_rows:
                    continue                                  # row absent when nothing sold
                qty = 2 if upc == 104 else 1
                price = round((2.0 + upc % 10) * qty * (0.8 if week % 5 == 0 else 1.0), 2)
                sale = "S" if week % 5 == 0 else ("B" if upc == 103 and week % 7 == 0 else "")
                ok = 0 if (store == 5 and week == 50 and upc == 102) else 1
                rows.append((upc, store, week, move, qty, price, sale, 25.0, ok, "0x0", "0x0"))
    df = pd.DataFrame(rows, columns=["UPC", "STORE", "WEEK", "MOVE", "QTY", "PRICE", "SALE", "PROFIT", "OK",
                                     "PRICE_HEX", "PROFIT_HEX"])
    p = folder / f"wana_csv_{int(zero_rows)}.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("wana.csv", df.to_csv(index=False))
    return p


IRPD_SALES_COLUMNS = ["Date", "Year", "Month", "Day", "DayOfWeek", "Time", "Hour", "InvoiceNumber", "ShiftPeriod",
                      "CashierID", "DrugCode", "DrugName", "Category", "DrugClass", "Manufacturer", "BatchNumber",
                      "ExpiryDate", "Quantity", "Unit", "PriceTier", "UnitPrice", "DiscountPct", "DiscountAmount",
                      "ServiceFee", "PackagingFee", "Subtotal", "InvoiceDiscountPct", "IsMember", "PromoDiscountPct",
                      "TaxAmount", "AdditionalFee", "PaymentType", "PrintCount", "TotalPrice", "RowNumber"]
IRPD_NO_LINES = ["2023-04-22", "2024-01-01", "2024-04-10", "2025-01-01", "2025-03-31", "2025-10-09", "2025-10-10"]


def dummy_irpd(folder: Path, seed: int = 2) -> Path:
    """P1 sold daily in Tab and on most days in Strip (two series); P2 rarely; P3 from 2024-10;
    P4 daily with Indonesian number strings; negative lines; no lines on the README dates."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-02", "2025-12-31", freq="D")
    lines = []
    for d in days:
        if str(d.date()) in IRPD_NO_LINES:
            continue
        def add(code, unit, q):
            lines.append({"Date": d.strftime("%Y-%m-%d"), "DrugCode": code, "Unit": unit, "Quantity": q})
        for _ in range(int(rng.integers(1, 4))):
            add("P1", "Tab", str(int(rng.integers(1, 10))))
        if rng.random() < 0.7:
            add("P1", "Strip", str(int(rng.integers(1, 3))))
        if rng.random() < 0.1:
            add("P2", "Fls", "1")
        if d >= pd.Timestamp("2024-10-01"):
            add("P3", "Box", "2")
        add("P4", "Tab", rng.choice(["1.000", "2", "0,5"]))
        if rng.random() < 0.05:
            add("P1", "Tab", "-2")
    s = pd.DataFrame(lines)
    for c in IRPD_SALES_COLUMNS:
        if c not in s:
            s[c] = 0
    s = s[IRPD_SALES_COLUMNS]
    p = folder / "irpd_dummy.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("README.md", "# dummy\n")
        z.writestr("processing script/generate_processed.py", "# dummy\n")
        z.writestr("raw_dataset/sales_raw.csv", "x\n")
        z.writestr("processed_dataset/sales_processed.csv", s.to_csv(index=False))
        z.writestr("processed_dataset/stock_processed.csv", "x\n")
        z.writestr("processed_dataset/EDA Notebook/01_Sales_Temporal_Trends.png", b"\x89PNG not a real file")
    return p


def spr_products(seed: int = 3):
    """(folder, barcode, category, first day, zero share) of the dummy products."""
    return [("Market 1", "7890000000011", "01", "2019-01-01", 0.1), ("Market 1", "7890000000028", "05", "2019-01-03", 0.2),
            ("Market 1", "7890000000035", "99", "2019-01-01", 0.8), ("Market 1", "7890000000042", "04", "2022-02-01", 0.1),
            ("Market2", "7890000000059", "03", "2019-01-02", 0.15), ("Market2", "7890000000066", "08", "2019-01-01", 0.3),
            ("Market2", "7890000000073", "09", "2019-01-05", 0.05)]


def spr_frame(first, zero_share, rng):
    days = pd.date_range(first, "2024-12-31", freq="D")
    q = rng.poisson(5, len(days)) + 1
    q[rng.random(len(days)) < zero_share] = 0
    q[0] = max(q[0], 1)
    q[(days.month == 12) & (days.day == 25)] = 0                     # closed on Christmas
    promo = (rng.random(len(days)) < 0.1).astype(int)
    price = np.round(5 + rng.normal(0, 0.3, len(days)), 2)
    promo[q == 0] = 0
    price = pd.Series(np.where(q == 0, np.nan, price)).ffill().to_numpy()
    hol = ((days.month == 1) & (days.day == 1)) | ((days.month == 12) & (days.day == 25))
    return pd.DataFrame({"Date": days.strftime("%Y-%m-%d"), "Quantity": q, "UnitValue": price, "OnPromotion": promo,
                         "ProductCost": np.round(price * 0.7, 3), "Holiday": hol.astype(int)})


def dummy_spr(folder: Path, seed: int = 3, modify=None, name="spr_dummy.zip") -> Path:
    rng = np.random.default_rng(seed)
    p = folder / name
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("data/", "")
        for m, bc, cat, first, zs in spr_products():
            f = spr_frame(first, zs, rng)
            if modify is not None:
                f = modify(f)
            z.writestr(f"data/{m}/{bc}_{cat}.csv", f.to_csv(index=False))
    return p


# ------------------------------------------------------------------------------ helpers
def frame_of(d):
    """(date, series label) -> row of base columns and covariates."""
    dates = d.panel.dates()[d.rows[0]]
    lab = np.array(d.info["series"])[d.rows[1]]
    f = pd.DataFrame(d.base, columns=d.base_names)
    f["y"] = d.panel.Y[d.rows]
    for j, c in enumerate(d.panel.cov_names):
        f["C_" + c] = d.panel.C[d.rows[0], d.rows[1], j]
    f["closed"] = d.panel.closed[d.rows]
    f.index = pd.MultiIndex.from_arrays([dates, lab], names=["date", "series"])
    return f


class Trap:
    def __init__(self, *a, **k):
        raise AssertionError("a data file was opened before the guard refused")


TMP = Path(tempfile.mkdtemp(prefix="arlrx2_s4_"))
STATE = {}


def built(key, fn):
    if key not in STATE:
        STATE[key] = fn()
    return STATE[key]


# ------------------------------------------------------------------------------- checks
@check("guard: load() refuses every confirmation dataset while the data are locked, before opening a file")
def _():
    state = guard.confirmation_status()[1]
    real = zipfile.ZipFile
    CD.zipfile.ZipFile = Trap
    os.environ["ARLRX2_FORCE_LOCK"] = "1"                     # locked, also after the registration
    try:
        for name in CD.DATASETS:
            try:
                CD.load(name)
            except guard.ConfirmationLocked:
                continue
            raise AssertionError(f"{name} was not refused")
    finally:
        CD.zipfile.ZipFile = real
        os.environ.pop("ARLRX2_FORCE_LOCK", None)
    return f"4 of 4 refused (repository state: {state})"


@check("guard: build_*() refuses a path inside data/confirm/ before opening it")
def _():
    real = zipfile.ZipFile
    CD.zipfile.ZipFile = Trap
    os.environ["ARLRX2_FORCE_LOCK"] = "1"
    try:
        for fn, p in ((CD.build_dff, CONFIRM / "dff" / "wana_csv.zip"), (CD.build_irpd, CONFIRM / "irpd" / "irpd_v3.zip"),
                      (CD.build_spr, CONFIRM / "spr" / "data.zip")):
            try:
                fn(p)
            except guard.ConfirmationLocked:
                continue
            raise AssertionError(f"{fn.__name__} was not refused")
    finally:
        CD.zipfile.ZipFile = real
        os.environ.pop("ARLRX2_FORCE_LOCK", None)
    return "3 of 3 refused"


@check("DFF: weekly grid from week 1 on Thursdays, demand = sum of move, flagged store-week is no record")
def _():
    p = dummy_dff(TMP, zero_rows=True)
    d = built("dff1", lambda: CD.build_dff(p))
    raw = pd.read_csv(zipfile.ZipFile(p).open("wana.csv"))
    assert d.panel.freq == "W" and pd.Timestamp(CD.DFF_WEEK1).dayofweek == 3
    assert (d.panel.dates().dayofweek == 3).all()
    f = frame_of(d)
    wk = lambda w: pd.Timestamp(CD.DFF_WEEK1) + pd.Timedelta(weeks=w - 1)  # noqa: E731
    exp = np.log1p(raw[(raw.STORE == 2) & (raw.WEEK == 30)].MOVE.sum())
    assert abs(f.loc[(wk(30), "2"), "y"] - exp) < 1e-9
    assert (wk(50), "5") not in f.index and (wk(49), "5") in f.index
    assert d.info["store_weeks_flagged"] == 1
    return f"rows {d.info['rows']}, series {d.info['series']}"


@check("DFF: selection keeps complete stores, drops a store opening after the window start and a store with few selling weeks")
def _():
    d = built("dff1", lambda: CD.build_dff(dummy_dff(TMP, zero_rows=True)))
    assert d.info["series"] == ["2", "5"], d.info["series"]
    c = d.info["selection"]["counts"]["0"]
    assert c == dict(candidates=4, qualified=2, selected=2), c
    return str(c)


@check("DFF: DealShare, PriceIndex (reference = UPC median over the training block) and Holiday weeks")
def _():
    p = dummy_dff(TMP, zero_rows=True)
    d = built("dff1", lambda: CD.build_dff(p))
    raw = pd.read_csv(zipfile.ZipFile(p).open("wana.csv"))
    assert d.info["audit"]["covariates_same_week"] is True
    f = frame_of(d)
    wk = lambda w: pd.Timestamp(CD.DFF_WEEK1) + pd.Timedelta(weeks=w - 1)  # noqa: E731
    train_end = pd.Timestamp(d.info["split"]["train"][1])
    raw["unit"] = raw.PRICE / raw.QTY
    raw["date"] = [wk(w) for w in raw.WEEK]
    ref = raw[(raw.date <= train_end) & (raw.OK == 1) & (raw.PRICE > 0)].groupby("UPC").unit.median()
    for w in (35, 140):
        g = raw[(raw.STORE == 2) & (raw.WEEK == w)]
        share = g.SALE.fillna("").isin(["B", "C", "S"]).mean()
        idx = np.mean(np.log(g.unit / g.UPC.map(ref)))
        r = f.loc[(wk(w), "2")]
        assert abs(r["C_DealShare"] - share) < 1e-9 and abs(r["C_PriceIndex"] - idx) < 1e-9, (w, r)
    hol = f.xs("2", level="series")["C_Holiday"]
    thanks = pd.Timestamp("1990-11-22")
    w = (thanks - pd.Timestamp(CD.DFF_WEEK1)).days // 7 + 1
    assert hol.loc[wk(w)] == 1 and hol.loc[wk(w + 1)] == 0
    return "two store-weeks and Thanksgiving 1990 as computed by hand"


@check("DFF: leakage audit switches covariates to one-week lags when rows exist only for sales")
def _():
    d = CD.build_dff(dummy_dff(TMP, zero_rows=False))
    a = d.info["audit"]
    assert a["covariates_same_week"] is False and a["zero_move_share_train"] == 0.0
    assert d.panel.cov_names == ["Holiday", "DealShare_lag1", "PriceIndex_lag1"]
    e = built("dff1", lambda: CD.build_dff(dummy_dff(TMP, zero_rows=True)))
    fa, fe = frame_of(d), frame_of(e)
    s = fe.xs("2", level="series")["C_DealShare"].shift(1)
    t = fa.xs("2", level="series")["C_DealShare_lag1"]
    common = s.index.intersection(t.index)[1:]
    assert np.allclose(s.loc[common], t.loc[common])
    return f"zero-move share {a['zero_move_share_train']}"


@check("IRPD: series = DrugCode x Unit; demand = sum of positive Quantity; Indonesian number format")
def _():
    p = dummy_irpd(TMP)
    d = built("irpd", lambda: CD.build_irpd(p))
    s = pd.read_csv(zipfile.ZipFile(p).open("processed_dataset/sales_processed.csv"), dtype=str)
    assert "P1|Tab" in d.info["series"] and "P1|Strip" in d.info["series"]
    f = frame_of(d)
    day = pd.Timestamp("2023-05-10")
    g = s[(s.Date == "2023-05-10") & (s.DrugCode == "P4")]
    q = g.Quantity.map({"1.000": 1000.0, "2": 2.0, "0,5": 0.5}).sum()
    assert abs(f.loc[(day, "P4|Tab"), "y"] - np.log1p(q)) < 1e-9
    g = s[(s.Date == "2023-05-10") & (s.DrugCode == "P1") & (s.Unit == "Tab")].Quantity.astype(float)
    assert abs(f.loc[(day, "P1|Tab"), "y"] - np.log1p(g[g > 0].sum())) < 1e-9
    assert d.info["lines_nonpositive"] == int((s.Quantity.str.startswith("-")).sum())
    return f"series {d.info['series']}"


@check("IRPD: days without lines are zero-demand rows marked closed; Holiday and Ramadan from the decrees")
def _():
    d = built("irpd", lambda: CD.build_irpd(dummy_irpd(TMP)))
    f = frame_of(d).xs("P1|Tab", level="series")
    for day in IRPD_NO_LINES:
        if pd.Timestamp(day) in f.index:
            r = f.loc[pd.Timestamp(day)]
            assert r["y"] == 0 and bool(r["closed"]), day
    assert d.info["days_without_lines"] == len(IRPD_NO_LINES)
    assert f.loc[pd.Timestamp("2023-04-21"), "C_Holiday"] == 1 and f.loc[pd.Timestamp("2023-05-10"), "C_Holiday"] == 0
    assert f.loc[pd.Timestamp("2025-08-18"), "C_Holiday"] == 1
    assert f.loc[pd.Timestamp("2024-03-12"), "C_Ramadan"] == 1 and f.loc[pd.Timestamp("2024-04-10"), "C_Ramadan"] == 0
    assert d.panel.planned[d.panel.dates().get_loc(pd.Timestamp("2025-01-01"))].all()
    n = {y: len(s.split()) for y, s in CD.ID_HOLIDAYS.items()}
    assert n == {2023: 27, 2024: 27, 2025: 28}, n       # 16+11, 17+10, 17+11 days
    return f"closed rows {d.info['closed_rows']}"


@check("IRPD: selection drops a rarely sold product and a product that starts after the window start")
def _():
    d = built("irpd", lambda: CD.build_irpd(dummy_irpd(TMP)))
    assert sorted(d.info["series"]) == ["P1|Strip", "P1|Tab", "P4|Tab"], d.info["series"]
    assert d.info["selection"]["window_periods"] == 365
    return str(d.info["selection"]["counts"])


@check("SPR: market folders with and without a space; series start at first sale; lagged promotion and price")
def _():
    p = dummy_spr(TMP)
    d = built("spr", lambda: CD.build_spr(p))
    assert d.info["markets"] == [1, 2] and d.info["files"] == 7
    assert d.info["series"] == ["M1_7890000000011", "M1_7890000000028", "M1_7890000000042", "M2_7890000000059",
                                "M2_7890000000066", "M2_7890000000073"], d.info["series"]     # 035: too many zeros
    z = zipfile.ZipFile(p)
    raw = pd.read_csv(z.open("data/Market 1/7890000000028_05.csv"), parse_dates=["Date"]).set_index("Date")
    f = frame_of(d).xs("M1_7890000000028", level="series")
    assert f.index[0] == raw.index[0] + pd.Timedelta(days=7)
    tr_end = pd.Timestamp(d.info["split"]["train"][1])
    ref = raw.loc[:tr_end, "UnitValue"].median()
    for day in pd.to_datetime(["2020-05-05", "2023-11-02"]):
        prev = raw.loc[day - pd.Timedelta(days=1)]
        assert f.loc[day, "C_Promo_lag1"] == prev.OnPromotion
        assert abs(f.loc[day, "C_Price_lag1"] - np.log(prev.UnitValue / ref)) < 1e-9
        assert abs(f.loc[day, "y"] - np.log1p(raw.loc[day, "Quantity"])) < 1e-9
        assert abs(f.loc[day, "Sales_lag1"] - np.log1p(prev.Quantity)) < 1e-5          # base is float32
        assert abs(f.loc[day, "Sales_roll7"] - np.log1p(raw.loc[day - pd.Timedelta(days=7):day - pd.Timedelta(days=1),
                                                                    "Quantity"]).mean()) < 1e-5
    xmas = f.loc[pd.Timestamp("2021-12-25")]
    assert xmas["closed"] and xmas["C_Holiday"] == 1
    return f"split {d.info['split']}"


@check("SPR pandemic origin: validation 2019-12-18 to 2020-03-10, test 2020-03-11 to 2020-04-21, later days dropped")
def _():
    d = built("spr_p", lambda: CD.build_spr(dummy_spr(TMP), pandemic=True))
    s = d.info["split"]
    assert s["validation"] == ["2019-12-18", "2020-03-10"] and s["test"] == ["2020-03-11", "2020-04-21"], s
    dates = d.panel.dates()
    assert dates[d.panel.i_val] == pd.Timestamp("2019-12-18") and dates[d.panel.i_test] == pd.Timestamp("2020-03-11")
    assert dates[-1] == pd.Timestamp("2020-04-21") and d.info["origins"] is None
    assert d.info["selection"]["window_periods"] == d.panel.i_val
    assert "M1_7890000000042" not in d.info["series"]
    return str(s)


@check("Selection and earlier rows do not depend on later outcomes (changes from the validation start on)")
def _():
    base = built("spr", lambda: CD.build_spr(dummy_spr(TMP)))
    cut = pd.Timestamp(base.info["split"]["validation"][0])

    def change(f):
        late = pd.to_datetime(f["Date"]) >= cut
        f.loc[late, "Quantity"] = f.loc[late, "Quantity"] * 7 + 3
        f.loc[late, "OnPromotion"] = 1 - f.loc[late, "OnPromotion"]
        f.loc[late, "UnitValue"] = f.loc[late, "UnitValue"] * 2
        return f
    alt = CD.build_spr(dummy_spr(TMP, modify=change, name="spr_changed.zip"))
    assert alt.info["series"] == base.info["series"] and alt.info["selection"] == base.info["selection"]
    a, b = frame_of(base), frame_of(alt)
    early = a.index.get_level_values("date") < cut
    pd.testing.assert_frame_equal(a[early], b.loc[a.index[early]])
    late = a.index.get_level_values("date") > cut
    assert not np.allclose(a.loc[late, "y"], b.loc[a.index[late], "y"])
    # the same for the pandemic origin with changes from its validation start on
    pb = built("spr_p", lambda: CD.build_spr(dummy_spr(TMP), pandemic=True))
    cut2 = pd.Timestamp(CD.PANDEMIC["val_start"])

    def change2(f):
        late = pd.to_datetime(f["Date"]) >= cut2
        f.loc[late, "Quantity"] = 0
        return f
    pa = CD.build_spr(dummy_spr(TMP, modify=change2, name="spr_changed2.zip"), pandemic=True)
    assert pa.info["series"] == pb.info["series"]
    a, b = frame_of(pb), frame_of(pa)
    early = a.index.get_level_values("date") < cut2
    pd.testing.assert_frame_equal(a[early], b.loc[a.index[early]])
    return f"{int(early.sum())} earlier rows identical in the pandemic case"


@check("Cap and permutation: at most CAP qualifiers per stratum, the same ones on every run")
def _():
    old = dict(CD.CAP)
    CD.CAP["spr"] = 1
    try:
        x = CD.build_spr(dummy_spr(TMP))
        y = CD.build_spr(dummy_spr(TMP))
    finally:
        CD.CAP.update(old)
    assert x.info["series"] == y.info["series"] and len(x.info["series"]) == 2
    assert {s[:2] for s in x.info["series"]} == {"M1", "M2"}
    c = x.info["selection"]["counts"]
    assert c["1"]["selected"] == 1 and c["2"]["selected"] == 1 and c["1"]["qualified"] == 3 and c["2"]["qualified"] == 3
    return f"{x.info['series']}"


@check("Rows are sorted by period, base and covariates are finite, rows align with the panel")
def _():
    out = []
    for key in ("dff1", "irpd", "spr", "spr_p"):
        d = STATE[key]
        t, u = d.rows
        assert np.all(np.diff(t) >= 0) and np.isfinite(d.base).all()
        assert np.isfinite(d.panel.Y[t, u]).all() and len(t) == np.isfinite(d.panel.Y).sum()
        assert np.allclose(d.panel.Y[t, u], frame_of(d)["y"].to_numpy())
        assert d.base_names[0] == "Store" and np.array_equal(d.base[:, 0], u)
        out.append(f"{d.name} {len(t)}")
    return ", ".join(out)


@check("Compatibility with Stage 3 code: make_cell, published linear and structural stage, adaptive stage, features")
def _():
    from arlrx2.published import published_stage1
    from arlrx2.splits import make_cell
    from arlrx2.stage1 import adaptive_stage1
    from arlrx2.stage2 import feature_matrix
    out = []
    for key in ("dff1", "irpd", "spr_p"):
        d = STATE[key]
        cell = make_cell(d, "primary")
        X = feature_matrix(cell.panel, cell.rows, cell.base)
        assert X.shape[0] == len(cell.y)
        p1, p2 = published_stage1(cell, "linear")
        assert np.isfinite(p2[cell.te]).all()
        q1, q2 = published_stage1(cell, "structural")
        assert np.isfinite(q2[cell.te]).all()
        r = adaptive_stage1(cell.full)
        assert np.isfinite(r.pred[cell.t[cell.te], cell.u[cell.te]]).mean() > 0.99
        out.append(f"{d.name}: {cell.describe()['rows']}")
    return "; ".join(out)


@check("The builders never name the IRPD EDA folder except to exclude it")
def _():
    src = (ROOT / "src" / "arlrx2" / "confirmdata.py").read_text(encoding="utf-8")
    code = [ln for ln in src.splitlines() if "EDA" in ln and not ln.strip().startswith(("#", '"""')) and "never opened" not in ln]
    assert all('"EDA" not in n' in ln for ln in code), code
    return f"{len(code)} line(s), exclusion only"


def main() -> int:
    res, n_ok = [], 0
    for name, fn in CHECKS:
        try:
            msg = fn() or ""
            res.append(dict(check=name, passed=True, detail=msg))
            n_ok += 1
            print(f"PASS  {name}  {msg}")
        except Exception as e:                                  # noqa: BLE001
            res.append(dict(check=name, passed=False, detail=f"{type(e).__name__}: {e}",
                            trace=traceback.format_exc(limit=4)))
            print(f"FAIL  {name}  {type(e).__name__}: {e}")
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    import subprocess
    commit = subprocess.run(["git", "--no-optional-locks", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    RESULTS_FILE.write_text(json.dumps(dict(passed=n_ok, total=len(CHECKS), platform=platform.platform(),
                                            python=platform.python_version(), commit=commit, checks=res), indent=1), encoding="utf-8")
    print(f"{n_ok} of {len(CHECKS)} checks passed -> {RESULTS_FILE.relative_to(ROOT)}")
    return 0 if n_ok == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
