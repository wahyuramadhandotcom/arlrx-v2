"""Code checks of components A, B and C on synthetic data only (decision D8).

    python tools/s2_00_component_check.py      writes results/stage2/component_check_<os>.json

Every check is an exact property or a hand computation; none looks at real data.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arlrx2 import gate as G                                      # noqa: E402
from arlrx2.panel import history, extra_history, to_panel         # noqa: E402
from arlrx2.paths import RESULTS                                  # noqa: E402
from arlrx2.stage1 import adaptive_stage1, discounted_ridge, design  # noqa: E402
from arlrx2.stage2 import feature_matrix, targets                 # noqa: E402

OUT = {}


def check(name: str, ok: bool, detail: str = "") -> None:
    OUT[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def make_frame(T=800, U=6, seed=0, shift_at=None):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2015-01-01", periods=T)
    rows = []
    for u in range(U):
        promo = rng.integers(0, 2, T)
        lvl = 4 + 0.3 * u + np.zeros(T)
        if shift_at is not None:
            lvl[shift_at:] += 0.8
        y = lvl + 0.4 * np.sin(2 * np.pi * d.dayofweek.to_numpy() / 7) + 0.3 * promo + rng.normal(0, 0.1, T)
        y[(d.month == 12) & (d.day == 25)] = 0.0
        rows.append(pd.DataFrame({"Date": d, "Store": u, "shop": u // 3, "y": y, "Promo": promo}))
    return pd.concat(rows, ignore_index=True)


def panel(frame, T=800, interact="Promo"):
    d = pd.date_range("2015-01-01", periods=T)
    return to_panel(frame, date="Date", series="Store", target="y", covariates=["Promo"], store="shop",
                    val_start=d[int(.7 * T)], test_start=d[int(.85 * T)], interact=interact)


def gate_checks():
    rng = np.random.default_rng(1)
    U, n = 40, 210
    s, day = np.repeat(np.arange(U), n), np.tile(np.arange(n), U)
    c = rng.normal(0, 1, U * n)
    s1 = np.full(U * n, 50.0)                       # far from 0: clipping never binds
    wtrue = np.clip(rng.normal(0.5, 0.2, U), 0, 1)
    y = s1 + wtrue[s] * c + rng.normal(0, 2.0, U * n)
    r = y - s1
    # identity behind decision D4: R2u > 0 <=> w_hat > 1/2
    num, den = np.bincount(s, r * c), np.bincount(s, c * c)
    r2u = 1 - np.bincount(s, (r - c) ** 2) / np.bincount(s, r * r)
    check("R2u > 0 is equivalent to least-squares weight > 1/2", np.array_equal(r2u > 0, num / den > 0.5))
    g = G.evidence_gate(y, s1, c, s, day)
    blk = day // 7
    A, D, nn = G.block_stats(r, c, s, blk, U, blk.max() + 1)
    w, s2, ok = G.ls_weights(A, D, nn)
    t, mu, mu0 = G.hyper(w, s2, ok)
    closed = np.clip((w / s2 + mu0 / t) / (1 / s2 + 1 / t), 0, 1)
    check("gate equals the closed-form posterior mean when clipping does not bind",
          np.max(np.abs(g.w - closed)) <= 0.0051, f"max abs diff {np.max(np.abs(g.w - closed)):.4f}, grid step 0.01")
    inf = G.combine(G.sse_curves(y, s1, c, s, U), D.sum(1), s2, ok, np.full(U, 1e12), mu0)
    check("tau2 -> infinity gives the per-series scalar gate", np.array_equal(inf, g.w_scalar))
    zero = G.combine(G.sse_curves(y, s1, c, s, U), D.sum(1), s2, ok, np.zeros(U), mu0)
    check("tau2 = 0 gives one common weight", np.ptp(zero) == 0 and abs(zero[0] - mu0) <= 0.0051)
    e = lambda x: float(np.sqrt(np.mean((x - wtrue) ** 2)))  # noqa: E731
    check("shrinkage recovers true weights better than the scalar gate (simulation)", e(g.w) < e(g.w_scalar),
          f"RMSE {e(g.w):.3f} vs {e(g.w_scalar):.3f}")
    noise = s1 + rng.normal(0, 2.0, U * n)
    g0 = G.evidence_gate(noise, s1, c, s, day)
    check("no residual signal: mean weight below the scalar gate", g0.w.mean() < g0.w_scalar.mean(),
          f"mean w {g0.w.mean():.3f} vs {g0.w_scalar.mean():.3f}")
    big = G.paule_mandel(np.r_[np.zeros(5), np.ones(5)], np.full(10, 1e-9))
    check("Paule-Mandel reduces to the sample variance when s2 -> 0", abs(big[0] - np.var(np.r_[np.zeros(5), np.ones(5)], ddof=1)) < 1e-6)
    # online gate: uses only earlier blocks
    ts = 140
    wo = G.online_gate(y, s1, c, s, day, ts)
    y2 = y.copy()
    y2[day >= 175] += 100
    wo2 = G.online_gate(y2, s1, c, s, day, ts)
    m = (day >= ts) & (day < 182)
    check("online gate: later outcomes do not change earlier weights", np.array_equal(wo[m], wo2[m]) and np.isnan(wo[day < ts]).all())
    v = day < ts
    first = (day >= ts) & (day < ts + 7)
    ref = G.evidence_gate(y[v], s1[v], c[v], s[v], day[v])
    check("online gate: first test block equals the validation gate", np.allclose(wo[first], ref.w[s[first]]))


def stage1_checks():
    f = make_frame()
    p = panel(f)
    d = p.dates()
    xm = (d.month == 12) & (d.day == 25)
    check("closures detected exactly on 25 December", np.array_equal(p.closed.all(1), np.asarray(xm)))
    check("planned closures start in the second year", p.planned[xm].all(1).tolist() == [False] + [True] * (xm.sum() - 1))
    H = history(p)
    k = np.flatnonzero(xm)[0] + 1
    check("history skips the closed day", np.allclose(H["last"][k], p.Y[k - 2]))
    for h in (1, 7):
        base = adaptive_stage1(p, h=h)
        cut = 600
        f2 = f.copy()
        f2.loc[f2.Date >= d[cut], "y"] += 5.0
        q = panel(f2)
        q.closed, q.planned = p.closed, p.planned
        alt = adaptive_stage1(q, h=h)
        same = np.array_equal(np.nan_to_num(base.pred[:cut + h]), np.nan_to_num(alt.pred[:cut + h]))
        moved = not np.allclose(base.pred[cut + h], alt.pred[cut + h])
        check(f"stage one, h={h}: forecasts use outcomes up to t-{h} only", same and moved)
        e0, e1 = extra_history(p, h), extra_history(q, h)
        check(f"second-stage history, h={h}: no look-ahead",
              all(np.array_equal(np.nan_to_num(e0[n][:cut + h]), np.nan_to_num(e1[n][:cut + h])) for n in e0))
    # recursion equals a direct weighted ridge solution
    X = design(p)
    P = discounted_ridge(p.Y, X, 91.0, p.closed)
    t, u = 500, 2
    j = np.arange(t)
    ok = np.isfinite(p.Y[j, u]) & ~p.closed[j, u] & np.isfinite(X[j, u]).all(1)
    rank = np.cumsum(ok[::-1])[::-1][ok] - 1
    w = 0.5 ** (rank / 91.0)
    Xo, yo = X[j, u][ok], p.Y[j, u][ok]
    K = np.eye(X.shape[2])
    K[0, 0] = 1e-6
    b = np.linalg.solve((Xo * w[:, None]).T @ Xo + K, (Xo * w[:, None]).T @ yo)
    check("recursion equals the direct discounted ridge solution", abs(P[t, u] - X[t, u] @ b) < 1e-8,
          f"abs diff {abs(P[t, u] - X[t, u] @ b):.1e}")
    r = adaptive_stage1(p)
    check("combination weights are non-negative and sum to one", np.allclose(r.weights.sum(2), 1) and (r.weights >= 0).all())
    # level shift: the adaptive stage recovers faster than the non-discounted one
    s = panel(make_frame(shift_at=690))
    a = adaptive_stage1(s)
    z = adaptive_stage1(s, half_lives=(np.inf,))
    e = lambda q_: float(np.sqrt(np.nanmean(np.where(s.closed, np.nan, s.Y - q_.pred)[697:] ** 2)))  # noqa: E731
    check("level shift: adaptive stage one has the lower error afterwards (simulation)", e(a) < e(z), f"{e(a):.3f} vs {e(z):.3f}")
    fz = adaptive_stage1(p, freeze_after=p.i_test)
    check("freeze_after leaves earlier forecasts unchanged",
          np.array_equal(np.nan_to_num(fz.pred[:p.i_test + 1]), np.nan_to_num(r.pred[:p.i_test + 1])))
    t_, u_ = np.nonzero(np.isfinite(r.pred) & ~p.closed)
    X2 = feature_matrix(p, (t_, u_), np.zeros((len(t_), 1)))
    y, s1 = p.Y[t_, u_], r.pred[t_, u_]
    for m in ("hybrid", "aug", "feature", "direct"):
        Xm, tg, off = targets(m, X2, y, s1)
        ok_ = np.allclose(tg + off, y) and Xm.shape[1] == X2.shape[1] + (m in ("aug", "feature"))
        check(f"mode {m}: offset + target = y, expected columns", ok_)


if __name__ == "__main__":
    gate_checks()
    stage1_checks()
    d = RESULTS / "stage2"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"component_check_{platform.system().lower()}.json").write_text(json.dumps(
        {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
         "pandas": pd.__version__, "n_checks": len(OUT), "all_ok": all(v["ok"] for v in OUT.values()), "checks": OUT}, indent=2))
    bad = [k for k, v in OUT.items() if not v["ok"]]
    print(f"{len(OUT) - len(bad)} of {len(OUT)} checks passed")
    sys.exit(1 if bad else 0)
