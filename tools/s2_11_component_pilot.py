"""Stage 2 pilot of components B and C on the development data (exploratory, decision D7).

    python tools/s2_11_component_pilot.py --dataset m5 [--learner lightgbm] [--leaves 31]
                                          [--modes hybrid,aug,feature,direct,direct_v1] [--seeds 42]
                                          [--stage1 main,nodiscount,frozen,noclosure]

Stage-one forecasts are cached in results/stage2/cache_stage1/ (git-ignored) under a key that
contains the hash of panel.py, stage1.py and devdata.py, so a changed code never reuses them.

Fixed settings (900 trees, learning rate 0.05), no tuning: the pilot asks whether the design
is worth developing, not how accurate it can be made. Output, one line per model:
results/stage2/component_pilot_<os>.csv (appended; the last line per key counts).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arlrx2 import devdata                                         # noqa: E402
from arlrx2.gate import evidence_gate                              # noqa: E402
from arlrx2.paths import RESULTS                                   # noqa: E402
from arlrx2.stage1 import adaptive_stage1                          # noqa: E402
from arlrx2.stage2 import feature_matrix, fit_predict, targets     # noqa: E402


def outcomes(d, pred, m):
    """Panel RMSE and per-series RMSE on the original scale; planned closures forecast 0."""
    t, u = d.rows[0][m], d.rows[1][m]
    q = np.where(d.panel.planned[t, u], 0.0, np.maximum(pred, 0.0))
    y = d.panel.Y[t, u]
    if d.panel.log:
        q, y = np.expm1(q), np.expm1(y)
    e = (y - q) ** 2
    n = np.bincount(u, minlength=len(d.panel.ids))
    return float(np.sqrt(e.mean())), np.sqrt(np.bincount(u, e, minlength=len(n)) / np.maximum(n, 1)), n > 0


VARIANTS = {"main": ("S1 adaptive (component B)", {}), "nodiscount": ("S1 no discounting", dict(half_lives=(np.inf,))),
            "frozen": ("S1 frozen after validation", "frozen"), "noclosure": ("S1 without closure handling", dict(closure_aware=False))}


def stage1_cached(d, key):
    src = Path(__file__).resolve().parents[1] / "src" / "arlrx2"
    h = hashlib.sha256(b"".join((src / f).read_bytes().replace(b"\r\n", b"\n") for f in ("panel.py", "stage1.py", "devdata.py")))
    f = RESULTS / "stage2" / "cache_stage1" / f"{d.name}_{key}_{h.hexdigest()[:10]}_{platform.system().lower()}.npy"
    if not f.exists():
        kw = dict(freeze_after=d.panel.i_test) if VARIANTS[key][1] == "frozen" else VARIANTS[key][1]
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, adaptive_stage1(d.panel, **kw).pred)
    return np.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=devdata.DATASETS)
    ap.add_argument("--learner", default="lightgbm", choices=("lightgbm", "xgboost"))
    ap.add_argument("--leaves", type=int, default=31, help="num_leaves (LightGBM) or max_depth (XGBoost)")
    ap.add_argument("--modes", default="hybrid,aug,feature,direct,direct_v1")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--stage1", default="main,nodiscount,frozen,noclosure")
    a = ap.parse_args()
    t0 = time.time()
    d = devdata.load(a.dataset)
    p = d.panel
    s1 = stage1_cached(d, "main")
    t, u = d.rows
    y, f = p.Y[t, u], s1[t, u]
    te, va, tr = t >= p.i_test, (t >= p.i_val) & (t < p.i_test), t < p.i_val
    fit_ok = np.isfinite(f) & ~p.closed[t, u]
    f0 = np.nan_to_num(f)
    ref = outcomes(d, f0[te], te)
    rows = []
    out = RESULTS / "stage2" / f"component_pilot_{platform.system().lower()}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    def report(model, pred, leaves=""):
        pr, s, h = outcomes(d, pred, te)
        geo = float(np.exp(np.mean(np.log(s[h] / ref[1][h]))))
        row = dict(dataset=a.dataset, model=model, learner=a.learner if leaves != "" else "", leaves=leaves,
                   seeds=a.seeds if leaves != "" else "", panel_rmse=round(pr, 4), vs_stage1_pct=round((pr / ref[0] - 1) * 100, 3),
                   geo_ratio_vs_stage1=round(geo, 5), n_series=int(h.sum()), n_worse_2pct=int((s[h] > 1.02 * ref[1][h]).sum()),
                   worst_ratio=round(float((s[h] / ref[1][h]).max()), 3), minutes=round((time.time() - t0) / 60, 2))
        new = not out.exists()
        with open(out, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(row, flush=True)
    for key in [k for k in a.stage1.split(",") if k]:
        report(VARIANTS[key][0], np.nan_to_num(stage1_cached(d, key)[t, u])[te])
    seeds = [int(x) for x in a.seeds.split(",")]
    params = (dict(n_estimators=900, num_leaves=a.leaves, learning_rate=0.05) if a.learner == "lightgbm"
              else dict(n_estimators=900, max_depth=a.leaves, learning_rate=0.05))
    X2 = feature_matrix(p, d.rows, d.base)
    for mode in [m for m in a.modes.split(",") if m]:
        X = d.base if mode == "direct_v1" else X2
        Xm, tg, off = targets("direct" if mode == "direct_v1" else mode, X, y, f0)
        use = np.isfinite(y) if mode == "direct_v1" else fit_ok
        c = fit_predict(a.learner, params, Xm[(tr | va) & use], tg[(tr | va) & use], Xm[te], seeds)
        report(mode if mode not in ("hybrid", "aug") else mode + ", w=1", off[te] + c, a.leaves)
        if mode in ("hybrid", "aug"):
            cv = fit_predict(a.learner, params, Xm[tr & use], tg[tr & use], Xm[va], seeds)
            k = fit_ok[va]
            blk = 7 if p.freq == "D" else 4
            g = evidence_gate(y[va][k], f0[va][k], cv[k], u[va][k], t[va][k], block=blk)
            look = lambda w: np.r_[w, 0.0][np.where(np.isin(u[te], g.series), np.searchsorted(g.series, u[te]), len(w))]  # noqa: E731
            report(mode + ", scalar gate", off[te] + look(g.w_scalar) * c, a.leaves)
            report(mode + ", panel gate", off[te] + g.w_panel * c, a.leaves)
            report(mode + ", evidence-weighted gate", off[te] + look(g.w) * c, a.leaves)


if __name__ == "__main__":
    main()
