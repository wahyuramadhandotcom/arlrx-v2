"""Stage 2 pilot of component A on the stored traces of the earlier study (exploratory, D7).

    python tools/s2_10_gate_pilot.py [--set m5|favorita|rossmann|pharma|all]

Nothing is fitted: first-stage forecasts and corrections are those of the published runs
(M5, Favorita: results/stage3/confirm/jobs, primary split; Rossmann, PharmaSales:
results/stage1 traces of the earlier repository). Rules compared per series:
  s1, ungated (w = 1), panel (validation argmin, published AR-LRX), scalar (per series),
  sa_main and soft (the earlier study's rules, stored weights; M5 and Favorita only),
  ewg (evidence-weighted gate), ewg_no_pool (shrinkage to 0 only), ewg_online.
Output: results/stage2/gate_pilot_<os>.csv (rewritten by every run with --set all).
"""
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arlrx2 import devdata                                         # noqa: E402
from arlrx2.gate import evidence_gate, online_gate                 # noqa: E402
from arlrx2.paths import RESULTS                                   # noqa: E402

STAGES = ("linear", "structural", "struct_linear", "ets")


def score(y, pred, si, U, inv):
    e = (inv(y) - inv(np.maximum(pred, 0.0))) ** 2
    n = np.bincount(si, minlength=U)
    return np.sqrt(np.bincount(si, e, minlength=U) / np.maximum(n, 1)), float(np.sqrt(e.mean()))


def compare(case, v, inv, block, stored=None):
    """v: yv, s1v, cv, sv, dv, yt, s1t, ct, st, dt"""
    yv, s1v, cv, sv, dv, yt, s1t, ct, st, dt = v
    g = evidence_gate(yv, s1v, cv, sv, dv, block=block)
    z = evidence_gate(yv, s1v, cv, sv, dv, block=block, pool=False)
    U = len(g.series)
    k = np.isin(st, g.series)
    yt, s1t, ct, st, dt = (a[k] for a in (yt, s1t, ct, st, dt))
    si = np.searchsorted(g.series, st)
    W = {"s1": np.zeros(U), "ungated": np.ones(U), "panel": np.full(U, g.w_panel), "scalar": g.w_scalar,
         **(stored(g.series) if stored else {}), "ewg": g.w, "ewg_no_pool": z.w}
    cat = lambda a, b: np.concatenate([a, b])  # noqa: E731
    wo = online_gate(cat(yv, yt), cat(s1v, s1t), cat(cv, ct), cat(sv, st), cat(dv, dt), int(dt.min()), block=block)[len(yv):]
    res = {r: score(yt, s1t + w[si] * ct, si, U, inv) for r, w in W.items()}
    res["ewg_online"] = score(yt, s1t + wo * ct, si, U, inv)
    h = np.bincount(si, minlength=U) > 0
    base, sc = res["s1"], res["scalar"]
    rows = []
    for r, (s, p) in res.items():
        q = s[h] / np.maximum(base[0][h], 1e-12)
        rows.append(dict(case=case, rule=r, panel_rmse=p, panel_vs_scalar_pct=(p / sc[1] - 1) * 100,
                         geo_ratio_vs_s1=float(np.exp(np.mean(np.log(np.maximum(q, 1e-9))))),
                         geo_vs_scalar_pct=(float(np.exp(np.mean(np.log(np.maximum(s[h], 1e-12) / np.maximum(sc[0][h], 1e-12))))) - 1) * 100,
                         n_series=int(h.sum()), n_worse_than_s1=int((q > 1 + 1e-9).sum()), n_worse_2pct=int((q > 1.02).sum()),
                         worst_vs_s1_pct=float((q.max() - 1) * 100), mu=g.mu, mu0=g.mu0, tau=g.tau))
    return rows


def panel_jobs(ds):
    J = devdata.earlier_repo() / "results" / "stage3" / "confirm" / "jobs" / ds / "primary"
    for c in STAGES:
        o = pd.read_pickle(J / f"{c}.pkl")
        t, d = o["trace"], o["decisions"].set_index("series")
        stored = lambda ids, d=d: {"sa_main": d["sa_main_w"].reindex(ids).fillna(0.0).to_numpy(),  # noqa: E731
                                   "soft": d["soft_w"].reindex(ids).fillna(0.0).to_numpy()}
        yield f"{ds}|{c}", (t["y_val"], t["s1_val"], t["corrections_val"][t["g_best"]], t["series_val"], t["days_val"],
                            t["y_test"], t["s1_test"], t["correction_test"], t["series_test"], t["days_test"]), np.expm1, 7, stored


def rossmann_jobs():
    R = devdata.earlier_repo() / "results" / "stage1"
    for v in ("V1", "V2", "V3"):
        z = np.load(R / f"s1a_trace_rossmann_{v}.npz")
        for c in STAGES[:3]:
            f = lambda n: z[f"{c}|{n}"]  # noqa: E731
            yield (f"rossmann_{v}|{c}", (f("y_val"), f("s1_val"), f("corrections_val")[int(f("g_best"))], z["val_store"], z["val_day"],
                                         f("y_test"), f("s1_test"), f("correction_test"), z["test_store"], z["test_day"]), np.expm1, 7, None)


def pharma_jobs():
    R = devdata.earlier_repo() / "results" / "stage1"
    for f, tag, pre in (("s1a_trace_pharma.npz", "linear", [""]), ("s1f_trace_pharma_ets.npz", "ets", [""]),
                        ("s1c_trace_pharma_origins.npz", "linear_origins", [f"origin{k}|" for k in range(4)])):
        z = np.load(R / f)
        for p in pre:
            for gr in ("daily", "weekly"):
                for fs in ("A_lag1", "B_rich"):
                    v = [[] for _ in range(10)]
                    for i, c in enumerate(devdata.PHARMA):
                        a = lambda n: z[f"{p}{gr}|{c}|{fs}|{n}"]  # noqa: E731
                        sc, n, m = a("y_val").std(), len(a("y_val")), len(a("y_test"))
                        for lst, x in zip(v, (a("y_val") / sc, a("s1_val") / sc, a("corrections_val")[int(a("g_best"))] / sc, np.full(n, i),
                                              np.arange(n) - n, a("y_test") / sc, a("s1_test") / sc, a("correction_test") / sc,
                                              np.full(m, i), np.arange(m))):
                            lst.append(x)
                    yield f"pharma|{tag}|{p}{gr}|{fs}", tuple(np.concatenate(x) for x in v), (lambda x: x), 7 if gr == "daily" else 4, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="all")
    a = ap.parse_args()
    gens = {"m5": lambda: panel_jobs("m5"), "favorita": lambda: panel_jobs("favorita"), "rossmann": rossmann_jobs, "pharma": pharma_jobs}
    out = RESULTS / "stage2"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in (gens if a.set == "all" else [a.set]):
        for job in gens[s]():
            rows += compare(*job[:4], stored=job[4])
            print(job[0], "done", flush=True)
    df = pd.DataFrame(rows).round(5)
    f = out / f"gate_pilot_{platform.system().lower()}.csv"
    if a.set != "all" and f.exists():
        old = pd.read_csv(f)
        df = pd.concat([old[~old.case.isin(df.case)], df], ignore_index=True)
    df.to_csv(f, index=False)
    df["group"] = df.case.str.split("|").str[0].str.replace(r"_V\d", "", regex=True)
    s = df.groupby(["group", "rule"], sort=False).agg(
        geo_ratio_vs_s1=("geo_ratio_vs_s1", lambda x: float(np.exp(np.mean(np.log(x))))), geo_vs_scalar_pct=("geo_vs_scalar_pct", "mean"),
        panel_vs_scalar_pct=("panel_vs_scalar_pct", "mean"), n=("n_series", "sum"), n_worse=("n_worse_than_s1", "sum"),
        n_worse_2pct=("n_worse_2pct", "sum"), worst_pct=("worst_vs_s1_pct", "max")).round(4)
    s.to_csv(out / f"gate_pilot_summary_{platform.system().lower()}.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
