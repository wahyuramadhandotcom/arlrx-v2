"""Stage 2, one bounded improvement round before Stage 3 (exploratory, decision D12).

    python tools/s2_13_improvement_pilot.py --dataset rossmann [--max-seconds 3000]   fit (resumable)
    python tools/s2_13_improvement_pilot.py --dataset rossmann --report               compare

Weaknesses addressed: the tie with LightGBM on Rossmann, and the cost of the gate there.
Candidates, fixed before any of them was run:
  base     the full model of D3-D6: correction of the residual model (hybrid), gate ewg
  E1       mean of two corrections: residual model and "stage one as a feature" (f(X,S1) - S1)
  E2       E1 plus the direct model (f(X) - S1): mean of three corrections
  E3       mean of the corrections of aug and feature
each with no gate, the evidence-weighted gate and the online gate. All members share inputs,
settings (900 trees, learning rate 0.05, 127 leaves; 31 for PharmaSales) and seed 42.
Controls, added after E1 to E3 had been seen, to separate the second target from plain averaging:
"hybrid x2", "aug x2", "feature x2" = the same model averaged over two seeds (42 and 1).
Reference: the mean of LightGBM alone over as many seeds (direct3: seeds 42, 1, 2).
Output: results/stage2/improvement_pilot_<os>.csv. Fitted arrays go to ARLRX_CACHE or
results/stage2/cache_improve (git-ignored).
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arlrx2 import devdata                                         # noqa: E402
from arlrx2.gate import evidence_gate, online_gate                 # noqa: E402
from arlrx2.paths import RESULTS                                   # noqa: E402
from arlrx2.stage2 import feature_matrix, make_learner, targets    # noqa: E402
from s2_11_component_pilot import outcomes, stage1_cached          # noqa: E402

CACHE = Path(os.environ.get("ARLRX_CACHE", RESULTS / "stage2" / "cache_improve"))
MODELS = [("hybrid", 42), ("feature", 42), ("direct", 42), ("aug", 42), ("direct", 1), ("direct", 2),
          ("hybrid", 1), ("aug", 1), ("feature", 1)]
H, F, D, A = ("hybrid", 42), ("feature", 42), ("direct", 42), ("aug", 42)
COMBOS = {"base": (H,), "E1": (H, F), "E2": (H, F, D), "E3": (A, F),
          "hybrid x2": (H, ("hybrid", 1)), "aug x2": (A, ("aug", 1)), "feature x2": (F, ("feature", 1))}


def prepare(name):
    f = CACHE / f"{name}_data.pkl"
    if f.exists():
        return pd.read_pickle(f)
    d = devdata.load(name)
    s1 = np.nan_to_num(stage1_cached(d, "main")[d.rows], nan=np.nan)
    out = dict(d=d, s1=s1, X=feature_matrix(d.panel, d.rows, d.base))
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, f)
    return out


def fit(name, max_seconds):
    t0 = time.time()
    todo = [(m, s, ph) for m, s in MODELS for ph in ("test", "val") if not (m == "direct" and s != 42 and ph == "val")
            and not (CACHE / f"{name}_{m}_{s}_{ph}.npy").exists()]
    if not todo:
        print("nothing to fit")
        return
    o = prepare(name)
    d, p = o["d"], o["d"].panel
    t, u = d.rows
    y, ok = p.Y[t, u], np.isfinite(o["s1"]) & ~p.closed[d.rows]
    s1 = np.nan_to_num(o["s1"])
    te, va, tr = t >= p.i_test, (t >= p.i_val) & (t < p.i_test), t < p.i_val
    leaves = 31 if name.startswith("pharma") else 127
    for m, s, ph in todo:
        if time.time() - t0 > max_seconds:
            print("time limit; run again to continue", flush=True)
            return
        X, tg, off = targets(m, o["X"], y, s1)
        a, b = ((tr | va) & ok, te) if ph == "test" else (tr & ok, va)
        q = make_learner("lightgbm", dict(n_estimators=900, num_leaves=leaves, learning_rate=0.05), s).fit(X[a], tg[a]).predict(X[b])
        np.save(CACHE / f"{name}_{m}_{s}_{ph}.npy", off[b] + q - s1[b])      # stored as a correction of S1
        print(name, m, s, ph, f"{time.time() - t0:.0f} s", flush=True)
    print("all fitted", flush=True)


def report(name):
    o = prepare(name)
    d, p = o["d"], o["d"].panel
    t, u = d.rows
    y, s1, ok = p.Y[t, u], np.nan_to_num(o["s1"]), np.isfinite(o["s1"]) & ~p.closed[d.rows]
    te, va = t >= p.i_test, (t >= p.i_val) & (t < p.i_test)
    blk = 7 if p.freq == "D" else 4
    g = lambda m, ph, s=42: np.load(CACHE / f"{name}_{m}_{s}_{ph}.npy")  # noqa: E731
    k, kt = ok[va], ok[te]
    ref = None
    rows = []

    def add(model, gate, pred):
        nonlocal ref
        pr, s, h = outcomes(d, pred, te)
        _, b, _ = outcomes(d, s1[te], te)
        ref = (pr, s) if ref is None else ref
        rows.append(dict(dataset=name, model=model, gate=gate, panel_rmse=round(pr, 4), panel_vs_direct3_pct=round((pr / ref[0] - 1) * 100, 3),
                         geo_vs_direct3_pct=round((float(np.exp(np.mean(np.log(s[h] / ref[1][h])))) - 1) * 100, 3),
                         n_worse_2pct_than_s1=int((s[h] > 1.02 * b[h]).sum()), n_series=int(h.sum())))
    add("direct3", "-", s1[te] + np.mean([g("direct", "test", s) for s in (42, 1, 2)], 0))
    add("direct1", "-", s1[te] + g("direct", "test"))
    add("stage one", "-", s1[te])
    add("feature", "-", s1[te] + g("feature", "test"))
    for c, mem in COMBOS.items():
        ct, cv = np.mean([g(m, "test", s) for m, s in mem], 0), np.mean([g(m, "val", s) for m, s in mem], 0)
        add(c, "none", s1[te] + ct)
        r = evidence_gate(y[va][k], s1[va][k], cv[k], u[va][k], t[va][k], block=blk)
        w = np.r_[r.w, 0.0][np.where(np.isin(u[te], r.series), np.searchsorted(r.series, u[te]), len(r.w))]
        add(c, "ewg", s1[te] + w * ct)
        cat = lambda a, b: np.concatenate([a[va][k], b[te][kt]])  # noqa: E731
        wo = online_gate(cat(y, y), cat(s1, s1), np.concatenate([cv[k], ct[kt]]), cat(u, u), cat(t, t), p.i_test, block=blk)[k.sum():]
        full = w.copy()
        full[kt] = wo
        add(c, "ewg_online", s1[te] + full * ct)
    f = RESULTS / "stage2" / f"improvement_pilot_{platform.system().lower()}.csv"
    df = pd.DataFrame(rows)
    if f.exists():
        old = pd.read_csv(f)
        df = pd.concat([old[old.dataset != name], df], ignore_index=True)
    df.to_csv(f, index=False)
    print(df[df.dataset == name].drop(columns="dataset").to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=devdata.DATASETS)
    ap.add_argument("--max-seconds", type=float, default=1e9)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report(a.dataset) if a.report else fit(a.dataset, a.max_seconds)
