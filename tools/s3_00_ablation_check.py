"""Checks of the Stage 3 code, before any ablation result is produced (decision D15).

    python tools/s3_00_ablation_check.py                       synthetic checks
    python tools/s3_00_ablation_check.py --data m5 pharma_weekly pharma_daily rossmann favorita
                                                               also agreement with the stored
                                                               traces of the earlier studies

Synthetic part: exact properties or hand computations. Data part: splits, published first
stages, the earlier gating rule and the stored reference lines must equal the files of the
earlier studies (reference machine). It prints no accuracy.
Output: results/stage3/ablation_check_<os>.json (entries of a run replace earlier ones).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arlrx2 import ablation_eval as E                                             # noqa: E402
from arlrx2 import ablation_fit as F                                              # noqa: E402
from arlrx2.ablation import FACTORIAL, FULL, ONE_OUT, distinct_trainings          # noqa: E402
from arlrx2.devdata import DevData, earlier_repo, load                            # noqa: E402
from arlrx2.panel import to_panel                                                 # noqa: E402
from arlrx2.paths import RESULTS                                                  # noqa: E402
from arlrx2.published import earlier, pharma_lags, published_stage1           # noqa: E402
from arlrx2.reference import sa_main_weights, stored_lines                    # noqa: E402
from arlrx2.splits import SPLITS, bounds, make_cell                               # noqa: E402
from arlrx2.stage2 import make_learner                                            # noqa: E402

OUT = {}
GRID = {"lightgbm": [dict(n_estimators=n, num_leaves=l, learning_rate=0.1) for n in (15, 30) for l in (5, 9)],
        "xgboost": [dict(n_estimators=n, max_depth=d, learning_rate=0.1) for n in (15, 30) for d in (2, 3)]}


def check(name: str, ok: bool, detail: str = "") -> None:
    OUT[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def synthetic(T=900, U=6, seed=0, change_from=None) -> DevData:
    rng = np.random.default_rng(seed)
    d = pd.date_range("2013-01-01", periods=T)
    fr = []
    for u in range(U):
        promo = rng.integers(0, 2, T)
        x = np.sin(np.arange(T) / 9.0 + u)
        y = 4 + 0.3 * u + 0.4 * np.sin(2 * np.pi * d.dayofweek.to_numpy() / 7) + 0.3 * promo + 0.3 * x * promo + rng.normal(0, 0.15, T)
        y[(d.month == 12) & (d.day == 25)] = 0.0
        fr.append(pd.DataFrame({"Date": d, "Store": u, "shop": u // 3, "y": y, "Promo": promo, "DayOfWeek": d.dayofweek + 1, "x": x}))
    f = pd.concat(fr).sort_values(["Date", "Store"]).reset_index(drop=True)
    if change_from is not None:
        f.loc[f.Date >= d[change_from + 1], "y"] += 1.5      # the first day is dropped below: period k = d[k + 1]
    f["lag1"] = f.groupby("Store")["y"].shift(1)
    f = f.dropna().reset_index(drop=True)
    a, b = d[int(.7 * T)], d[int(.85 * T)]
    p = to_panel(f, date="Date", series="Store", target="y", covariates=["Promo", "x"], store="shop", val_start=a, test_start=b, interact="Promo")
    t = f["Date"].to_numpy("datetime64[D]").astype(np.int64) - p.t0
    n = ["Store", "DayOfWeek", "Promo", "lag1", "x"]
    return DevData("m5", p, (t, f["Store"].to_numpy()), f[n].to_numpy(np.float32), n)      # name m5: closures, 42/84 origins


def job(c, name, grids=GRID):
    return F.run_job(c, name, n_jobs=1, seeds=(42, 1), grids=grids)


def synthetic_checks():
    cf = E.configurations()
    check("registry: 26 configurations, 16 trainings (D10)", len(cf) == 26 and len(distinct_trainings()) == 16)
    check("registry: the full model is the aug model with the evidence-weighted gate (D12)",
          ONE_OUT["full"] == FULL == FACTORIAL["F111"] and FULL["mode"] == "aug" and FULL["gate"] == "ewg")
    d = synthetic()
    T = d.panel.shape[0]
    b = [bounds("m5", d.panel, s) for s in SPLITS]
    check("origins: 42 test days, 84 validation days, steps of 42, the latest ends on the last day",
          b[0] == (d.panel.i_val, d.panel.i_test, T) and all((e - s, s - v, T - e) == (42, 84, 42 * k) for k, (v, s, e) in enumerate(b[1:])))
    c = make_cell(d, "roll1")
    check("a cell holds no row after its test block; blocks do not overlap",
          c.t.max() == b[2][2] - 1 and c.panel.shape[0] == b[2][2] and bool((c.tr.astype(int) + c.va + c.te == 1).all()))

    # prefix property behind `choose`
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(3000, 6)).astype(np.float32), rng.normal(size=3000)
    for ln in ("lightgbm", "xgboost"):
        g = dict(num_leaves=9) if ln == "lightgbm" else dict(max_depth=3)
        long = make_learner(ln, dict(n_estimators=60, learning_rate=0.1, **g), 42, 1).fit(X, y)
        short = make_learner(ln, dict(n_estimators=25, learning_rate=0.1, **g), 42, 1).fit(X, y)
        diff = np.max(np.abs(F.predict_n(long, X, 25) - short.predict(X)))
        check(f"{ln}: the first n trees of a longer model are the shorter model", diff < 1e-6, f"max abs diff {diff:.1e}")

    # leakage: outcomes changed from a given period on must not touch anything decided earlier
    names = ["adaptive__lightgbm__v2__aug", "linear__xgboost__v1__hybrid", "structural__lightgbm__v2__aug", "none__lightgbm__v2__direct"]
    for what, start in (("test", "i_test"), ("validation", "i_val")):
        k = getattr(d.panel, start)
        d2 = synthetic(change_from=k)
        ch = np.flatnonzero((np.nan_to_num(d2.panel.Y) != np.nan_to_num(d.panel.Y)).any(1))
        check(f"leakage test: the first changed period is the first {what} period", ch[0] == k)
        d2.panel.closed, d2.panel.planned = d.panel.closed, d.panel.planned
        c1, c2 = make_cell(d, "primary"), make_cell(d2, "primary")
        # the choice of a configuration may depend on validation outcomes, so that part uses one configuration
        g = GRID if what == "test" else {ln: v[:1] for ln, v in GRID.items()}
        for n in names:
            a1, a2 = job(c1, n, g), job(c2, n, g)
            s1a, s1b = (F.stage1_rows(c, n.split("__")[0] if n[0] != "n" else "adaptive") for c in (c1, c2))
            if what == "test":
                first = c1.t == c1.panel.i_test
                ok = a1["meta"]["params"] == a2["meta"]["params"] and np.array_equal(a1["val"], a2["val"]) \
                    and np.array_equal(a1["test"][:, first[c1.te]], a2["test"][:, first[c1.te]]) \
                    and np.array_equal(s1a[0][c1.va], s1b[0][c1.va]) and np.array_equal(s1a[1][first], s1b[1][first]) \
                    and not np.array_equal(a1["test"], a2["test"])
                check(f"{n}: test outcomes do not change choice, validation output or the first test day", ok)
            else:
                first = c1.t == c1.panel.i_val
                ok = np.array_equal(a1["val"][:, first[c1.va]], a2["val"][:, first[c1.va]]) and np.array_equal(s1a[0][first], s1b[0][first]) \
                    and not np.array_equal(a1["val"], a2["val"])
                check(f"{n}: validation outcomes do not change the first validation day", ok)
    c1 = make_cell(d, "primary")
    o = job(c1, names[0])
    p1, p2 = F.stage1_rows(c1, "adaptive")
    G = E.gate_weights(c1, p1, p2, o["val"].mean(0), o["test"].mean(0), ["ewg", "scalar", "panel", "sa_main", "ewg_no_pool", "ungated", "ewg_online"])
    c3 = make_cell(d, "primary")
    c3.y = np.where(c3.te, c3.y + 3, c3.y)
    H = E.gate_weights(c3, p1, p2, o["val"].mean(0), o["test"].mean(0), ["ewg", "scalar", "panel", "sa_main", "ewg_no_pool"])
    check("validation gates ignore test outcomes", all(np.array_equal(G[g]["rows"], H[g]["rows"]) for g in H))
    fb = (c1.t[c1.te] - c1.panel.i_test) < 7
    check("online gate equals the validation gate in the first test block", np.allclose(G["ewg_online"]["rows"][fb], G["ewg"]["rows"][fb]))
    r = job(c1, "none__lightgbm__v2__refit91")
    dr = job(c1, "none__lightgbm__v2__direct")
    s0 = (c1.t[c1.te] - c1.panel.i_test) < 91
    check("refitted LightGBM equals the fixed one until its first refit", np.array_equal(r["test"][:, s0], dr["test"][:, s0])
          and not np.array_equal(r["test"][:, ~s0], dr["test"][:, ~s0]))

    # evaluation by hand
    f = np.zeros(int(c1.te.sum())) + 4.0
    N, S = E.counts(c1), E.sse_cells(c1, f)
    t, u = c1.t[c1.te], c1.u[c1.te]
    hand = np.sqrt(np.mean((np.expm1(c1.y[c1.te]) - np.where(c1.panel.planned[t, u], 0, np.expm1(4.0)))[u == 2] ** 2))
    check("series RMSE on the original scale, planned closures 0", abs(E.series_rmse(S, N)[2] - hand) < 1e-9)
    one = np.ones((1, N.shape[0])), np.ones((1, N.shape[1]))
    a, g = E.replicate(S, N, *one)
    check("bootstrap with unit weights returns the point estimates",
          abs(a[0] - np.log(np.sqrt(S.sum() / N.sum()))) < 1e-12 and abs(g[0] - np.mean(np.log(E.series_rmse(S, N)))) < 1e-12)
    w1, w2 = E.draws(8, 12)[0], E.draws(8, 42)[0]
    check("series draws are shared by the splits of a dataset", np.array_equal(w1, w2))

    # factorial contrasts recover a known additive model with one interaction
    v = {k: 1 + 0.5 * int(k[1]) - 0.2 * int(k[2]) + 0.1 * int(k[3]) + 0.4 * int(k[2]) * int(k[3]) for k in FACTORIAL}
    e = {k: float(x) for k, x in E.effects(v).items()}
    check("factorial effects: known values recovered", np.allclose([e["A"], e["B"], e["C"], e["BC"], e["AB"], e["AC"], e["ABC"]],
                                                                  [0.5, 0.0, 0.3, 0.2, 0, 0, 0]))
    freeze_checks(cf)


def freeze_checks(cf):
    def table(**change):
        rows = []
        for n, c in cf.items():
            for ds in E.GROUPS:
                for s in SPLITS:
                    if c["s1"] == "ets" and ds == "rossmann" and c["mode"] != "none":
                        continue
                    v = change.get(n, {})
                    rows.append(dict(config=n, dataset=ds, split=s, log_ratio=0.0 if n == "full" else np.log(v.get(ds, v.get("all", 1.0))),
                                     n_harmed=v.get("harm", 10) if n != "full" else 10))
        return pd.DataFrame(rows)
    f = lambda **k: E.freeze(table(**{a.replace("_", "-", 1): b for a, b in k.items()}))  # noqa: E731
    check("freezing: ties keep the full model", f()["chosen"] == "full")
    check("freezing: 0.4 % better is not enough", f(B_linear=dict(all=0.996))["chosen"] == "full")
    check("freezing: 0.6 % better everywhere replaces it", f(B_linear=dict(all=0.994))["chosen"] == "B-linear")
    check("freezing: a loss of 0.6 % on one dataset blocks it", f(B_linear=dict(all=0.97, m5=1.006))["chosen"] == "full")
    check("freezing: daily and weekly PharmaSales count as one dataset",
          abs(E.scores(table(**{"B-linear": dict(pharma_daily=0.98, pharma_weekly=1.0)})).loc["B-linear", "score"] - np.log(0.98) / 8) < 1e-12)
    check("freezing: online gate needs no additional harmed series",
          f(A_online=dict(all=0.99, harm=10))["chosen"] == "A-online" and f(A_online=dict(all=0.99, harm=11))["chosen"] == "full")
    check("freezing: the harm rule concerns the online gate only", f(A_scalar=dict(all=0.99, harm=11))["chosen"] == "A-scalar")
    check("freezing: the best score wins among several", f(A_scalar=dict(all=0.99), B_linear=dict(all=0.98))["chosen"] == "B-linear")
    check("freezing: a level missing on one dataset cannot be chosen", f(B_ets=dict(all=0.5))["chosen"] == "full")
    t = table(**{"B-linear": dict(all=0.9)})
    check("freezing: no decision while a cell is missing", E.freeze(t.drop(index=t.index[(t.config == "A-panel") & (t.split == "roll2")][0]))["chosen"] is None)


# ------------------------------------------------------------------- agreement with stored runs
def data_checks(name: str):
    d = load(name)
    R = earlier_repo() / "results"
    _, P, SG = earlier()
    c0 = make_cell(d, "primary")
    check(f"{name}: primary split and closures are those of Stage 2",
          (c0.panel.i_val, c0.panel.i_test) == (d.panel.i_val, d.panel.i_test) and np.array_equal(c0.panel.closed, d.panel.closed))
    if name in ("m5", "favorita"):
        for sp in ("primary", "roll3"):
            c = make_cell(d, sp)
            J = R / "stage3" / "confirm" / "jobs" / name / sp
            for kind in ("linear", "structural") + (("ets",) if name == "m5" else ()):
                o = pd.read_pickle(J / f"{kind}.pkl")
                tr = o["trace"]
                p1, p2 = published_stage1(c, kind, n_jobs=max(1, (os.cpu_count() or 1) - 1))
                a, b = np.isfinite(p1) & c.va, np.isfinite(p2) & c.te
                ok = len(tr["s1_val"]) == a.sum() and len(tr["s1_test"]) == b.sum() and np.array_equal(tr["days_test"] - c.panel.t0, c.t[b]) \
                    and np.array_equal(tr["series_test"], c.panel.ids[c.u[b]])
                df = max(np.max(np.abs(tr["s1_val"] - p1[a])), np.max(np.abs(tr["s1_test"] - p2[b]))) if ok else np.inf
                if kind != "ets" or not ok:
                    check(f"{name} {sp}: {kind} first stage equals the stored trace", df < 1e-4, f"max abs diff {df:.1e} (log scale)")
                else:                               # numerical optimiser: equal up to its tolerance, not bit for bit across systems
                    e = np.abs(tr["s1_test"] - p2[b])
                    r = np.sqrt(np.mean((tr["y_test"] - p2[b]) ** 2)) / np.sqrt(np.mean((tr["y_test"] - tr["s1_test"]) ** 2)) - 1
                    check(f"{name} {sp}: ets first stage agrees with the stored trace", np.median(e) < 1e-4 and abs(r) < 1e-4 and df < 0.05,
                          f"median diff {np.median(e):.1e}, max {df:.1e} (log scale), RMSE ratio - 1 = {r:.1e}")
                if kind == "linear":
                    q = o["decisions"].set_index("series")
                    w = sa_main_weights(tr["y_val"], tr["s1_val"], tr["corrections_val"][tr["g_best"]], tr["series_val"], tr["days_val"], 7,
                                        q["w_star"].to_numpy(), q.index.to_numpy())
                    check(f"{name} {sp}: earlier gating rule gives the stored weights", np.allclose(w, q["sa_main_w"]), f"{len(w)} series")
    if name.startswith("pharma"):
        from arlrx2.devdata import PHARMA
        gr = name.split("_")[1]
        for sp in SPLITS[1:]:
            c = make_cell(d, sp)
            z = np.load(R / "stage1" / "s1c_trace_pharma_origins.npz")
            p1, p2 = published_stage1(c, "linear")
            df = 0.0
            for j, cat in enumerate(PHARMA):
                k = f"origin{sp[-1]}|{gr}|{cat}|B_rich|"
                m = c.u == j
                sc = np.median(z[k + "y_test"][c.y[m & c.te] > 0] / c.y[m & c.te][c.y[m & c.te] > 0])
                for v, w in ((z[k + "s1_test"], p2[m & c.te]), (z[k + "s1_val"], p1[m & c.va])):
                    df = max(df, np.max(np.abs(v / sc - w)) if len(v) == len(w) else np.inf)
            check(f"{name} {sp}: linear first stage per product equals the stored trace", df < 1e-6,
                  f"max abs diff {df:.1e} SD; lags {pharma_lags(c).tolist()}")
    if name == "rossmann":
        z = np.load(R / "stage1" / "s1a_trace_rossmann_V3.npz")
        for kind in ("linear", "structural"):
            p1, p2 = published_stage1(c0, kind)
            df = max(np.max(np.abs(z[f"{kind}|s1_val"] - p1[c0.va])), np.max(np.abs(z[f"{kind}|s1_test"] - p2[c0.te])))
            check(f"{name} primary: {kind} first stage equals the stored trace", df < 1e-3, f"max abs diff {df:.1e} (log scale)")
    for sp in SPLITS:
        c = make_cell(d, sp)
        L = [(n, len(r) / c.te.sum()) for n, r, _ in stored_lines(c)]
        check(f"{name} {sp}: stored reference lines match the test rows", len(L) > 0 and min(x for _, x in L) > 0.95,
              f"{len(L)} lines, covered share {min(x for _, x in L):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--skip-synthetic", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if not a.skip_synthetic:
        synthetic_checks()
    for n in a.data:
        data_checks(n)
    f = RESULTS / "stage3" / f"ablation_check_{platform.system().lower()}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    old = old["checks"] if old.get("fit_code") == F.code_hash() else {}
    if not a.skip_synthetic:
        old = {k: v for k, v in old.items() if k.split(" ")[0].rstrip(":") in ("m5", "favorita", "rossmann", "pharma_daily", "pharma_weekly")}
    allc = {**old, **OUT}
    f.write_text(json.dumps({"platform": platform.platform(), "python": platform.python_version(), "fit_code": F.code_hash(),
                             "n_checks": len(allc), "all_ok": all(v["ok"] for v in allc.values()), "checks": allc}, indent=2),
                 encoding="utf-8", newline="\n")
    bad = [k for k, v in OUT.items() if not v["ok"]]
    print(f"{len(OUT) - len(bad)} of {len(OUT)} checks passed")
    sys.exit(1 if bad else 0)
