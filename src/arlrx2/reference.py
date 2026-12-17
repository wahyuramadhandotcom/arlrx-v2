"""Earlier gating rule and reference lines for the Stage 3 evaluation (decisions D10, D15).

Nothing here influences a fitted model, so this file is not part of the code hash of the
stored trainings. The earlier pre-registered rule uses the bootstrap of `sag.series_gate`
unchanged; the stored lines are the result files of the earlier studies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .devdata import PHARMA, earlier_repo
from .published import SEASON, earlier
from .splits import Cell

SA_PCT, SA_MIN_BLOCKS, SA_BOOT = 10, 10, 2000       # frozen in the earlier study


# ----------------------------------------------------------- earlier pre-registered gate
def sa_main_weights(y, s1, c, series, day, block: int, w_scalar, ids) -> np.ndarray:
    """w_scalar of a series if the 10th bootstrap percentile of its uncentred R2res is above 0
    and its validation rows fall in at least 10 blocks, otherwise 0."""
    _, _, SG = earlier()
    out = np.zeros(len(ids))
    day0 = int(np.min(day))
    order = np.argsort(series, kind="stable")
    s = np.asarray(series)[order]
    lo, hi = np.searchsorted(s, ids, "left"), np.searchsorted(s, ids, "right")
    r = np.asarray(y, float) - np.asarray(s1, float)
    for i, sid in enumerate(ids):
        k = order[lo[i]:hi[i]]
        lab = np.unique((np.asarray(day)[k] - day0) // block, return_inverse=True)[1]
        if lab.max() + 1 < SA_MIN_BLOCKS:
            continue
        bu = SG.bootstrap_blocks(r[k], np.asarray(c, float)[k], lab, SA_BOOT, np.random.default_rng(SG.SEED + int(sid)))[1]
        if np.all(np.isfinite(bu)) and np.percentile(bu, SA_PCT) > 0:
            out[i] = w_scalar[i]
    return out


# ------------------------------------------------------------------- stored reference lines
def seasonal_naive(cell: Cell) -> np.ndarray:
    """Test forecasts. Retail: median of series x day of week x promotion key on training +
    validation (as published); PharmaSales: the value one season earlier."""
    tv = ~cell.te
    if cell.name.startswith("pharma"):
        return cell.panel.Y[cell.t[cell.te] - SEASON[cell.panel.freq], cell.u[cell.te]]
    n = cell.base_names
    f = pd.DataFrame({k: cell.base[:, n.index(k)] for k in ("Store", "DayOfWeek", "Promo")})
    m = f[tv].assign(_y=cell.y[tv]).groupby(["Store", "DayOfWeek", "Promo"])["_y"].median().rename("_m").reset_index()
    q = f[cell.te].merge(m, on=["Store", "DayOfWeek", "Promo"], how="left")["_m"].to_numpy()
    return np.where(np.isnan(q), np.median(cell.y[tv]), q)


def stored_lines(cell: Cell):
    """Yield (name, test rows covered, forecasts on them) from the result files of the
    earlier studies (reference machine, nothing refitted). Observed values are compared with
    the cell's own, so a wrong alignment cannot pass."""
    R = earlier_repo() / "results"
    rows = np.flatnonzero(cell.te)
    pos = {}

    def place(series, period, y, scale=1.0):
        if not pos:
            pos.update(index=pd.Series(rows, index=cell.t[rows] * cell.panel.shape[1] + cell.u[rows]))
        j = np.clip(np.searchsorted(cell.panel.ids, series), 0, cell.panel.shape[1] - 1)
        r = pos["index"].reindex(np.asarray(period) * cell.panel.shape[1] + j).to_numpy(float)
        r = np.where(cell.panel.ids[j] == series, r, np.nan)                # series outside this panel (smoke tests)
        ok = np.isfinite(r)
        r = r[ok].astype(int)
        if not np.allclose(cell.y[r], np.asarray(y, float)[ok] / scale, atol=1e-5):
            raise ValueError("stored forecasts do not match the test rows")
        return r, ok

    if cell.name in ("m5", "favorita"):
        J = R / "stage3" / "confirm" / "jobs" / cell.name / cell.split
        o = pd.read_pickle(J / "linear.pkl")
        tr, dec = o["trace"], o["decisions"].set_index("series")
        r, ok = place(tr["series_test"], tr["days_test"] - cell.panel.t0, tr["y_test"])
        yield "AR-LRX (published, linear)", r, tr["test_pred"][ok]
        w = pd.Series(tr["series_test"]).map(dec["sa_main_w"]).fillna(0.0).to_numpy()
        yield "AR-LRX, earlier pre-registered rule", r, np.maximum(tr["s1_test"] + w * tr["correction_test"], 0.0)[ok]
        for f, nm in (("xgboost", "XGBoost (published inputs)"), ("lightgbm", "LightGBM (published inputs)")):
            o = pd.read_pickle(J / f"{f}.pkl")
            r, ok = place(o["series_test"], o["days_test"] - cell.panel.t0, o["y_test"])
            yield nm, r, o["test_pred"][ok]
    elif cell.name == "rossmann":
        prim = cell.split == "primary"
        z = np.load(R / "stage1" / ("s1a_trace_rossmann_V3.npz" if prim else "s1c_trace_rossmann_origins.npz"))
        o = "" if prim else f"origin{cell.split[-1]}|"
        s, d, f = z[o + "test_store"], z[o + "test_day"], "struct_linear|" if prim else o
        r, ok = place(s, np.asarray(d) - cell.panel.t0, z[f + "y_test"])
        yield "AR-LRX (published, structural-linear)", r, z[f + "test_pred"][ok]
    else:
        k = "" if cell.split == "primary" else f"origin{cell.split[-1]}|"
        z = np.load(R / "stage1" / ("s1a_trace_pharma.npz" if not k else "s1c_trace_pharma_origins.npz"))
        gr, out, T = cell.name.split("_")[1], [], cell.panel.shape[0]
        for j in range(cell.panel.shape[1]):
            c = PHARMA[int(cell.panel.ids[j])]
            g = lambda n, c=c: z[f"{k}{gr}|{c}|B_rich|{n}"]  # noqa: E731
            y, n = g("y_test"), len(g("y_test"))
            i = T - n + int(np.argmax(y))
            sc = float(y.max() / cell.panel.Y[i, j])                     # the panel's unit of this product
            r, ok = place(np.full(n, cell.panel.ids[j]), np.arange(T - n, T), y, sc)
            out.append((r, g("test_pred")[ok] / sc))
        yield "AR-LRX (published, linear, per product)", np.concatenate([a for a, _ in out]), np.concatenate([b for _, b in out])
