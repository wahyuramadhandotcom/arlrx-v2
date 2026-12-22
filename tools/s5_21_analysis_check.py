"""Checks of the confirmation analysis (D26), on dummy archives and synthetic numbers only.

    python tools/s5_21_analysis_check.py [--work <folder>]    writes results/confirm/analysis_check_<os>.json

The dummy archives are those of tools/s4_00_confirmdata_check.py. Tree jobs are fitted with
the tiny grid of the runner's smoke test (tools/s5_10_confirm_run.py --quick); deep-learning
forecasts are synthetic files in the layout of tools/s5_30_dl_run.py. No file under
data/confirm/ is opened. --work keeps the jobs in a folder, so that a stopped check can
continue. The official analysis refuses to start unless this record shows that every check
passed with the code now in src/ and tools/.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from arlrx2 import ablation_eval as E                                   # noqa: E402
from arlrx2 import confirm as C                                         # noqa: E402
from arlrx2 import confirm_deep as CDL                                  # noqa: E402
from arlrx2 import confirm_eval as CE                                   # noqa: E402
from arlrx2 import deep as D                                            # noqa: E402
from arlrx2.ablation_fit import JobStore                                # noqa: E402
from arlrx2.paths import RESULTS                                        # noqa: E402
import s4_00_confirmdata_check as G                                     # noqa: E402
import s5_20_confirm_analyse as A                                       # noqa: E402
import s5_90_compare_rerun as R                                         # noqa: E402

OUT = {}
PY = [sys.executable, "-W", "ignore"]


def check(name: str, fn) -> None:
    t0 = time.time()
    try:
        detail = fn() or ""
        OUT[name] = dict(ok=True, detail=str(detail), seconds=round(time.time() - t0, 1))
        print(f"PASS  {name}  {detail}", flush=True)
    except Exception as e:                                          # noqa: BLE001
        OUT[name] = dict(ok=False, detail=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=5))
        print(f"FAIL  {name}  {type(e).__name__}: {e}", flush=True)


def git(*a) -> str:
    r = subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "?"


def archives(folder: Path) -> Path:
    if not all((folder / f).exists() for f in ("wana_csv.zip", "irpd_v3.zip", "data.zip")):
        gen = folder / "gen"
        gen.mkdir(parents=True, exist_ok=True)
        shutil.copy(G.dummy_dff(gen, zero_rows=True), folder / "wana_csv.zip")
        shutil.copy(G.dummy_irpd(gen), folder / "irpd_v3.zip")
        shutil.copy(G.dummy_spr(gen), folder / "data.zip")
    return folder


def fake_deep(root: Path, src: Path, data) -> int:
    """Synthetic deep-learning files: LightGBM forecasts with noise, layout of s5_30_dl_run.py."""
    st, ds_ = JobStore(root.parent / "trees"), D.DeepStore(root)
    n_files = 0
    for ds in CDL.DATASETS:
        cell = C.make_cell(data[ds], "primary")
        base = st.load(ds, "primary", "none__lightgbm__v2__direct")["test"].mean(0)
        rng = np.random.default_rng(7)
        for m in CDL.MODELS[ds]:
            if m == "chronos":
                rows = D.test_index(cell, D.chronos_sample(cell))
                k = int(np.ceil(len(rows) / D.CHUNK))
                for i in range(k):
                    r = rows.iloc[i * D.CHUNK:(i + 1) * D.CHUNK].pos.to_numpy()
                    ds_.save(ds, f"chronos_part{i}", dict(job=f"chronos_part{i}", part=i, parts=k, confirm_code=CDL.code_hash()),
                             pos=r, forecast=(base[r] + rng.normal(0, 0.1, len(r))).astype(np.float32))
                    n_files += 1
                continue
            ds_.save(ds, f"{m}_select", dict(job=f"{m}_select", confirm_code=CDL.code_hash()))
            for s in D.SEEDS:
                ds_.save(ds, f"{m}_seed{s}", dict(job=f"{m}_seed{s}", confirm_code=CDL.code_hash()),
                         forecast=(base + rng.normal(0, 0.1, len(base))).astype(np.float32))
            n_files += 1 + len(D.SEEDS)
    return n_files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, help="keep dummy archives and jobs here (resumable)")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    work = (a.work or Path(tempfile.mkdtemp(prefix="arlrx2_s5an_"))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    src, trees, deep = archives(work / "arch"), work / "trees", work / "deep"
    r = subprocess.run(PY + [str(ROOT / "tools" / "s5_10_confirm_run.py"), "--source", str(src), "--out", str(trees), "--quick"],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print("the tree jobs on the dummy archives failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        return 1
    data = {n: C.load(n, src) for n in C.DATASETS}
    store = JobStore(trees)
    if not CE.deep_status(deep)["done"] == CE.deep_status(deep)["expected"]:
        fake_deep(deep, src, data)
    cache = work / "cache_s1"

    def cell_fc(ds, sp, d=None):
        c = C.make_cell(d or data[ds], sp)
        fc, gates = CE.cell_forecasts(c, store, cache)
        return c, fc, gates

    def settings():
        assert (CE.N_BOOT, CE.SEED_BOOT, CE.ALPHA) == (2000, 20261221, 0.05)
        assert abs(CE.NI_MARGIN - np.log(1.005)) < 1e-15 and CE.PRIMARY == ("dff", "irpd", "spr")
        assert {h: s["comparator"] for h, s in CE.HYPOTHESES.items()} == {"H1": "S-direct", "H2": "B-linear", "H3": "A-scalar"}
        assert [s["bound"] for s in CE.HYPOTHESES.values()] == [0.0, 0.0, CE.NI_MARGIN]
        cf = CE.configurations()
        assert cf["S-direct"] == dict(s1="adaptive", learner="lightgbm", features="v2", mode="direct", gate="-", seeds=5)
        assert {k: v for k, v in cf["B-linear"].items() if k != "s1"} == {k: v for k, v in cf["full"].items() if k != "s1"}
        assert {k: v for k, v in cf["A-scalar"].items() if k != "gate"} == {k: v for k, v in cf["full"].items() if k != "gate"}
        w1, w2 = E.draws(40, 6, n_boot=50, seed=CE.SEED_BOOT)[0], E.draws(40, 9, n_boot=50, seed=CE.SEED_BOOT)[0]
        assert np.array_equal(w1, w2)
        return "2,000 replicates, seed 20261221, alpha 0.05, bound 0.5 %; comparators differ from the full model in one factor only"
    check("registered settings; H1-H3 comparators; series weights shared by splits with different numbers of blocks", settings)

    def same_as_stage3():
        out = []
        for ds, sp in (("dff", "primary"), ("irpd", "roll3"), ("spr", "primary")):
            c, fc, _ = cell_fc(ds, sp)
            res = CE.evaluate_cell(c, fc, {}, n_boot=300, seed=E.SEED_BOOT)        # Stage 3 draws its own seed
            ref, reps3 = E.evaluate_cell(c, fc, n_boot=300)
            m = res["cells"].merge(ref, on=["dataset", "split", "config"], suffixes=("", "_3"))
            assert len(m) == len(fc) and (m.n_undefined == 0).all()
            assert np.allclose(m.log_ratio, m.log_ratio_3, atol=1e-12) and np.allclose(m.panel_vs_full_pct, m.panel_vs_full_pct_3, atol=1e-9)
            assert np.array_equal(m.n_harmed, m.n_harmed_3)
            for n in fc:
                for j in (0, 1):
                    assert np.allclose(res["reps"][n][j], reps3[n][j] - reps3["full"][j], atol=2e-6), (ds, n, j)
            out.append(f"{ds} {sp}")
        return "; ".join(out) + ": points and replicates equal those of ablation_eval"
    check("paired statistic equals the Stage 3 statistic when every ratio is defined (points, replicates, harmed series)",
          same_as_stage3)

    def independent():
        c, fc, _ = cell_fc("irpd", "primary")
        res = CE.evaluate_cell(c, fc, {}, n_boot=50)["cells"].set_index("config")
        te = c.te
        y = np.expm1(c.y[te])
        t, u = c.t[te], c.u[te]

        def rmse(f):
            p = np.where(c.panel.planned[t, u], 0.0, np.expm1(np.maximum(f, 0.0)))
            e = pd.Series((y - p) ** 2).groupby(u)
            return np.sqrt(e.mean()), np.sqrt(((y - p) ** 2).mean())
        (sf, pf), (sd, pd_) = rmse(fc["full"][0]), rmse(fc["S-direct"][0])
        assert abs(res.loc["S-direct", "log_ratio"] - np.mean(np.log(sd / sf))) < 1e-10
        assert abs(res.loc["S-direct", "panel_rmse"] - pd_) < 1e-8 and abs(res.loc["full", "panel_rmse"] - pf) < 1e-8
        return f"S-direct against full: {CE.pct(res.loc['S-direct', 'log_ratio']):.3f} % by both routes"
    check("statistic recomputed independently from the outcomes (original scale, clipping, planned closures)", independent)

    def complementary():
        c, fc, _ = cell_fc("irpd", "primary")
        n_te = int(c.te.sum())
        res = CE.evaluate_cell(c, fc, {"LightGBM, same inputs": (np.arange(n_te), fc["S-direct"][0], ("full",))}, n_boot=50)
        cl, cp = res["cells"].set_index("config"), res["comparators"].set_index("comparator")
        te = c.te
        y, t, u = np.expm1(c.y[te]), c.t[te], c.u[te]

        def fin(f):
            return np.where(c.panel.planned[t, u], 0.0, np.expm1(np.maximum(f, 0.0)))
        pf, pd_ = fin(fc["full"][0]), fin(fc["S-direct"][0])
        mf, md = (pd.Series(np.abs(y - x)).groupby(u).mean() for x in (pf, pd_))
        ok = (mf > 0) & (md > 0)
        geo = np.mean(np.log(md[ok] / mf[ok]))
        lg = lambda v: np.log1p(v / 100)                                  # noqa: E731
        assert abs(lg(cl.loc["S-direct", "mae_geo_vs_full_pct"]) - geo) < 1e-10
        assert abs(lg(cl.loc["S-direct", "mae_panel_vs_full_pct"]) - np.log(np.abs(y - pd_).sum() / np.abs(y - pf).sum())) < 1e-10
        assert abs(cl.loc["S-direct", "mean_error"] - (pd_ - y).mean()) < 1e-9
        assert abs(cl.loc["S-direct", "rel_bias_pct"] - 100 * (pd_ - y).sum() / y.sum()) < 1e-9
        assert abs(cl.loc["full", "mae_geo_vs_full_pct"]) < 1e-12 and abs(cl.loc["full", "rel_bias_pct"] - 100 * (pf - y).sum() / y.sum()) < 1e-9
        r = cp.loc["LightGBM, same inputs"]
        assert abs(lg(r["ref_vs_it_mae_geo_pct"]) + geo) < 1e-10                  # full against the line: sign reversed
        assert abs(r["comparator_rel_bias_pct"] - cl.loc["S-direct", "rel_bias_pct"]) < 1e-9
        assert abs(r["reference_rel_bias_pct"] - cl.loc["full", "rel_bias_pct"]) < 1e-9
        assert np.isfinite(cl[["mae_geo_lo", "mae_geo_hi"]].to_numpy()).all() and (cl.mae_geo_lo <= cl.mae_geo_hi).all()
        return (f"S-direct against full by MAE {CE.pct(geo):.3f} % (geometric mean of series MAE ratios) by both routes; "
                f"relative bias {cl.loc['S-direct', 'rel_bias_pct']:.2f} %")
    check("complementary metrics (MAE ratios, mean error, relative bias) recomputed independently from the outcomes (D29)",
          complementary)

    def undefined():
        c, fc, _ = cell_fc("irpd", "roll0")
        N = E.counts(c)
        wu, wb = E.draws(*N.shape, n_boot=200)
        te = c.te
        exact = fc["S-direct"][0].copy()
        s0 = int(np.flatnonzero(N.sum(1) > 0)[0])
        k = c.u[te] == s0
        exact[k] = np.where(c.panel.planned[c.t[te][k], s0], 0.0, c.y[te][k])
        Ea, Eb = E.sse_cells(c, fc["full"][0]), E.sse_cells(c, exact)
        assert Eb[s0].sum() < 1e-20
        r, q = CE.paired(Ea, Eb, N, wu, wb), CE.paired(Eb, Ea, N, wu, wb)
        has = (N.sum(1) > 0) & (np.arange(len(N)) != s0)
        want = np.mean(0.5 * np.log(Ea[has].sum(1) / Eb[has].sum(1)))
        assert r["n_undefined"] == 1 and r["n_series"] == int(has.sum()) and abs(r["geo"] - want) < 1e-12
        assert abs(r["geo"] + q["geo"]) < 1e-12 and np.allclose(r["geo_r"], -q["geo_r"], equal_nan=True)
        empty = wu[:, has].sum(1) == 0                     # replicates that drew no series with a defined ratio
        assert np.array_equal(np.isnan(r["geo_r"]), empty)
        x = CE.conservative(r["geo_r"])
        assert np.isinf(x[empty]).all() and np.mean(x >= 0) >= np.mean(empty)
        return (f"1 series with zero error left out and counted; {r['n_series']} series used; antisymmetric; "
                f"{int(empty.sum())} of {len(empty)} replicates without a defined ratio count against the hypothesis")
    check("a series with zero error under one forecast is left out on both sides and counted; empty replicates count against",
          undefined)

    def limits():
        rng = np.random.default_rng(3)
        n = 0
        for R in (2000, 1999, 200):
            x = rng.normal(0, 1, R)
            xs = np.sort(x)
            for b in np.concatenate([xs[-120:], rng.normal(1.6, 0.3, 200), [0.0]]):
                assert (CE.upper_limit(x) < b) == (np.mean(x >= b) <= CE.ALPHA), (R, b)
                n += 1
        return f"{n} bounds, including every order statistic near the limit"
    check("one-sided limit below the bound exactly when the bootstrap p value is at most 0.05", limits)

    def holm_ok():
        from statsmodels.stats.multitest import multipletests
        rng = np.random.default_rng(5)
        for _ in range(200):
            p = rng.choice([rng.uniform(0, 0.02), rng.uniform(0, 1), 0.0, 1.0], size=9)
            assert np.allclose(CE.holm(p), multipletests(p, method="holm")[1], atol=1e-12)
        return "200 random sets of nine p values: identical to statsmodels"
    check("Holm-adjusted p values equal those of statsmodels", holm_ok)

    def decisions():
        rng = np.random.default_rng(11)
        R, pts, reps = 2000, [], {}
        truth = {("S-direct", "dff"): 0.03, ("S-direct", "irpd"): 0.0, ("S-direct", "spr"): 0.004,
                 ("B-linear", "dff"): 0.02, ("B-linear", "irpd"): 0.02, ("B-linear", "spr"): -0.01,
                 ("A-scalar", "dff"): -0.002, ("A-scalar", "irpd"): -0.01, ("A-scalar", "spr"): 0.0}
        for ds in CE.PRIMARY:
            for sp in C.splits_of(ds):
                reps[ds, sp] = {}
                for (cf, d), v in truth.items():
                    if d != ds:
                        continue
                    g = (v + rng.normal(0, 0.002, R)).astype(np.float32)
                    reps[ds, sp][cf] = (g, g)
                    pts.append(dict(dataset=ds, split=sp, config=cf, log_ratio=v, n_series=10, n_undefined=0))
        pts = pd.DataFrame(pts)
        t = CE.tests(pts, reps).set_index(["hypothesis", "dataset"])
        want = {("H1", "dff"): True, ("H1", "irpd"): False, ("H1", "spr"): True, ("H2", "dff"): True, ("H2", "irpd"): True,
                ("H2", "spr"): False, ("H3", "dff"): True, ("H3", "irpd"): False, ("H3", "spr"): True}
        got = {k: bool(t.loc[k, "supported"]) for k in want}
        assert got == want, got
        assert np.allclose(t.p_holm, CE.holm(t.p_one_sided.to_numpy()))
        g = reps["dff", "primary"]["S-direct"][1].copy()
        g[:150] = np.nan                                          # 7.5 % of replicates undefined in one split
        reps2 = {k: dict(v) for k, v in reps.items()}
        reps2["dff", "primary"] = dict(reps2["dff", "primary"], **{"S-direct": (g, g)})
        t2 = CE.tests(pts, reps2).set_index(["hypothesis", "dataset"])
        assert t2.loc[("H1", "dff"), "p_one_sided"] >= 0.075 and not bool(t2.loc[("H1", "dff"), "supported"])
        assert t2.loc[("H1", "dff"), "n_rep_undefined"] == 150
        del reps["spr", "roll2"]["A-scalar"]
        u = CE.tests(pts, reps)
        assert not u.complete.all() and u.p_holm.isna().all() and u.supported.isna().all()
        s = CE.tests(pts, reps, "primary split only")
        assert s.complete.all() and s.n_splits.eq(1).all()
        return ("9 of 9 decisions as constructed; undefined replicates count against; an incomplete set gives no decision; "
                "sensitivity uses the primary split")
    check("decision rule on constructed effects: superiority (H1, H2), non-inferiority at 0.5 % (H3), Holm, incomplete sets",
          decisions)

    def plan_rows():
        out = []
        for ds in ("dff", "irpd", "spr", "spr_pandemic"):
            c, fc, gates = cell_fc(ds, "primary")
            want = set(CE.configurations()) - ({"B-ets"} if ds == "dff" else set())
            assert set(fc) == want, sorted(set(fc) ^ want)
            same = np.array_equal(fc["B-noclosure"][0], fc["full"][0])
            assert same == (ds == "dff"), ds
            assert not np.array_equal(fc["F000-sa_main"][0], fc["F000"][0]) or ds == "dff"
            assert all(np.isfinite(f).all() for f, _ in fc.values())
            out.append(f"{ds} {len(fc)}")
        return ", ".join(out) + " configurations; B-noclosure equals the full model only on DFF; no B-ets on DFF"
    check("forecasts follow the confirmation plan (B-noclosure own job on IRPD and SPR, no ETS on DFF, earlier rule row)", plan_rows)

    def lines_ok():
        out = []
        for ds in ("dff", "irpd", "spr", "spr_pandemic"):
            for sp in ("primary", "roll1") if ds != "spr_pandemic" else ("primary",):
                c, fc, _ = cell_fc(ds, sp)
                L = CE.reference_lines(c, store, cache, fc, D.DeepStore(deep))
                assert ("ETS" in L) == (ds != "dff")
                assert ("LightGBM, same inputs, refitted every 91 days" in L) == (sp == "primary" and ds != "spr_pandemic")
                dl = {n for n in L if n in CE.DEEP_NAMES.values()}
                want = {CE.DEEP_NAMES[m] for m in CDL.MODELS.get(ds, ())} if sp == "primary" else set()
                assert dl == want, (ds, sp, dl)
                for n, (pos, f, refs) in L.items():
                    assert len(pos) == len(f) and np.isfinite(f).all() and set(refs) <= {"full", "S-direct"}, n
            out.append(ds)
        return "lines per dataset and split as registered (deep models on the primary split of DFF, IRPD, SPR; LSTM on SPR)"
    check("reference lines: ETS except DFF, refit on primary splits, deep-learning lines where registered", lines_ok)

    def naive():
        c = C.make_cell(data["dff"], "primary")
        f = CE.seasonal_naive(c)
        t, u = c.t[c.te], c.u[c.te]
        v = np.where(t >= 52, c.panel.Y[np.maximum(t - 52, 0), u], np.nan)
        ok = np.isfinite(v)
        assert ok.any() and np.allclose(f[ok], v[ok])
        d = data["irpd"]
        c = C.make_cell(d, "roll2")
        f = CE.seasonal_naive(c)
        dow = np.asarray(c.panel.dates()[c.t].dayofweek)
        tv = ~c.te
        for i in np.random.default_rng(1).choice(int(c.te.sum()), 25, replace=False):
            uu, dd = c.u[c.te][i], dow[c.te][i]
            m = tv & (c.u == uu) & (dow == dd)
            if m.any():
                assert abs(f[i] - np.median(c.y[m])) < 1e-12
        Y = d.panel.Y.copy()
        Y[c.panel.i_test:] = Y[c.panel.i_test:] * 2 + 1
        c2 = C.make_cell(dataclasses.replace(d, panel=dataclasses.replace(d.panel, Y=Y)), "roll2")
        assert np.array_equal(CE.seasonal_naive(c2), f)
        return f"DFF: value 52 weeks earlier on {int(ok.sum())} rows; IRPD: series x weekday median, unchanged when test outcomes change"
    check("seasonal naive: DFF 52 weeks earlier; daily series x day-of-week median on training + validation only", naive)

    def no_leak():
        d = data["irpd"]
        c1, fc1, g1 = cell_fc("irpd", "primary")
        Y = d.panel.Y.copy()
        last = d.panel.shape[0] - 1
        Y[last] = Y[last] * 3 + 1
        d2 = dataclasses.replace(d, panel=dataclasses.replace(d.panel, Y=Y))
        c2, fc2, g2 = cell_fc("irpd", "primary", d2)
        early = c1.t[c1.te] < last
        assert pd.DataFrame(g1).equals(pd.DataFrame(g2))
        for n in fc1:
            assert np.allclose(fc1[n][0][early], fc2[n][0][early], atol=1e-10), n
        return f"{len(fc1)} configurations, {len(g1)} gates unchanged"
    check("changing the outcomes of the last test period changes no gate and no forecast of an earlier test period", no_leak)

    an = work / "analysis"

    def end_to_end():
        cmd = PY + [str(ROOT / "tools" / "s5_20_confirm_analyse.py"), "--source", str(src), "--trees", str(trees), "--deep", str(deep),
                    "--out", str(an), "--n-boot", "200"]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert all((an / f).exists() for f in R.ANALYSIS_FILES)
        dec = json.loads((an / "decision.json").read_text(encoding="utf-8"))
        assert dec["complete"] and len(dec["decisions"]) == 9 and all(x["supported"] in (True, False) for x in dec["decisions"])
        for hh in CE.HYPOTHESES:
            k = sum(x["supported"] for x in dec["decisions"] if x["hypothesis"] == hh)
            assert dec["claims"][hh] == CE.claim(k)
        assert CE.claim(3).startswith("general") and CE.claim(0).startswith("not") and CE.claim(2).startswith("limited: supported on 2")
        h = pd.read_csv(an / "hypotheses.csv")
        assert len(h) == 18 and h.p_holm.notna().all() and set(h.analysis) == set(CE.ANALYSES)
        assert (h.below_bound == (h.p_one_sided <= CE.ALPHA)).all()
        man = pd.read_csv(an / "jobs_manifest.csv")
        n_deep = CE.deep_status(deep)["expected"]
        assert len(man) == CE.tree_status(trees)["expected"] + n_deep, len(man)
        first = (an / "hypotheses.csv").read_bytes()
        t0 = time.time()
        r2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert r2.returncode == 0 and (an / "hypotheses.csv").read_bytes() == first
        return f"18 test rows, 9 decisions, claims as D26b, {len(man)} job files in the manifest; second run from the cache in {time.time() - t0:.1f} s, identical"
    check("analysis end to end on dummy jobs: every output, nine decisions, manifest; a second run gives identical tables",
          end_to_end)

    def incomplete():
        t2, d2 = work / "trees_incomplete", work / "deep_incomplete"
        for s, t in ((trees, t2), (deep, d2)):
            if t.exists():
                shutil.rmtree(t)
            shutil.copytree(s / "jobs", t / "jobs")
        (t2 / "jobs" / "spr" / "roll2" / "none__xgboost__v2__direct.npz").unlink()
        base = PY + [str(ROOT / "tools" / "s5_20_confirm_analyse.py"), "--source", str(src), "--out", str(work / "an_x"), "--n-boot", "50"]
        r = subprocess.run(base + ["--trees", str(t2), "--deep", str(deep)], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 2, r.stdout[-800:]
        ro = work / "rerun_x"
        r = subprocess.run(PY + [str(ROOT / "tools" / "s5_90_compare_rerun.py"), "--out", str(ro), "--source", str(src),
                                 "--trees", str(t2), "--deep", str(deep), "--n-boot", "50"], cwd=ROOT, capture_output=True, text=True)
        st = json.loads((ro / "completeness.json").read_text(encoding="utf-8"))
        assert r.returncode == 2 and st["tree_jobs"]["missing"] == ["spr/roll2/none__xgboost__v2__direct"], (r.returncode, st)
        (d2 / "jobs" / "spr" / "chronos_part0.npz").unlink()
        r = subprocess.run(base + ["--trees", str(trees), "--deep", str(d2)], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 2
        shutil.rmtree(d2)
        shutil.copytree(deep / "jobs", d2 / "jobs")
        z = D.DeepStore(d2).load("irpd", "tide_seed1")
        meta = {k: v for k, v in z["meta"].items() if k not in ("code", "platform", "python", "threads")}
        D.DeepStore(d2).save("irpd", "tide_seed1", dict(meta, confirm_code="other"), forecast=z["forecast"])
        r = subprocess.run(base + ["--trees", str(trees), "--deep", str(d2)], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 1 and "other code" in r.stdout
        shutil.rmtree(t2)
        shutil.rmtree(d2)
        return "missing tree job: exit 2 (analysis and s5_90, listed in completeness.json); missing Chronos piece: exit 2; other code: exit 1"
    check("incomplete or mixed job sets: no analysis (exit 2), s5_90 lists the open jobs; jobs of other code stop (exit 1)",
          incomplete)

    def comparison():
        s, _ = R.compare(an, an)
        assert s["reproduced"] and s["n_tree_rows"] > 0
        out = []

        def variant(name, fn):
            v = work / f"an_{name}"
            if v.exists():
                shutil.rmtree(v)
            shutil.copytree(an, v, ignore=shutil.ignore_patterns("cache_eval"))
            fn(v)
            return R.compare(v, an)

        def scale(col_file, mask_fn, col, k):
            def f(v):
                t = pd.read_csv(v / col_file)
                m = mask_fn(t)
                t.loc[m, col] = t.loc[m, col] * k
                t.to_csv(v / col_file, index=False, lineterminator="\n")
            return f
        first_cell = lambda t: t.index == 0                                                         # noqa: E731
        deep_row = lambda t: (t.comparator == "TiDE").to_numpy() & (np.arange(len(t)) == np.argmax((t.comparator == "TiDE").to_numpy()))  # noqa: E731
        s, t = variant("out", scale("cells.csv", first_cell, "panel_rmse", 1.006))
        assert not s["reproduced"] and not s["tree_rows_within_tolerance"] and int((t.ok == False).sum()) == 1   # noqa: E712
        s, _ = variant("in", scale("cells.csv", first_cell, "panel_rmse", 1.004))
        assert s["reproduced"]
        s, _ = variant("deep", scale("comparators.csv", deep_row, "comparator_panel_rmse", 1.05))
        assert s["reproduced"] and s["worst_deep_rel_diff_pct"] > 4.9

        def flip(v):
            h = pd.read_csv(v / "hypotheses.csv")
            i = h.index[h.analysis == "decisive"][0]
            h.loc[i, "supported"] = not bool(h.loc[i, "supported"])
            h.to_csv(v / "hypotheses.csv", index=False, lineterminator="\n")
        s, _ = variant("flip", flip)
        assert not s["reproduced"] and not s["decisions_identical"]
        s, _ = variant("info", scale("cells_info.csv", first_cell, "rows_test", 2))
        assert not s["reproduced"] and not s["same_data"]

        def code(v):
            d = json.loads((v / "decision.json").read_text(encoding="utf-8"))
            d["eval_code"] = "other"
            (v / "decision.json").write_text(json.dumps(d), encoding="utf-8")
        s, _ = variant("code", code)
        assert not s["reproduced"] and not s["same_code_and_settings"]
        r = subprocess.run(PY + [str(ROOT / "tools" / "s5_90_compare_rerun.py"), "--rerun", str(work / "an_in"), "--reference", str(an)],
                           cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0 and json.loads((work / "an_in" / "comparison.json").read_text())["reproduced"]
        for n in ("out", "in", "deep", "flip", "info", "code"):
            shutil.rmtree(work / f"an_{n}", ignore_errors=True)
        out.append("ok")
        return ("identical: reproduced; tree cell +0.6 %: not; +0.4 %: reproduced; deep line +5 %: reported only; "
                "flipped decision, other data or other code: not")
    check("re-run comparison: tolerance 0.5 % on tree-based panel RMSE, identical decisions, data and code", comparison)

    def guard_analysis():
        r = subprocess.run(PY + [str(ROOT / "tools" / "s5_20_confirm_analyse.py")], cwd=ROOT, capture_output=True, text=True,
                           env={**os.environ, "ARLRX2_FORCE_LOCK": "1"})
        assert r.returncode == 1 and "locked" in r.stdout, r.stdout[-800:]
        r = subprocess.run(PY + [str(ROOT / "tools" / "s5_20_confirm_analyse.py"), "--n-boot", "10"], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 1
        return "official analysis refused while locked; test options refused without dummy archives"
    check("the official analysis refuses while the data are locked and accepts no test option", guard_analysis)

    if a.work is None:
        shutil.rmtree(work, ignore_errors=True)
    ok = all(v["ok"] for v in OUT.values())
    f = RESULTS / "confirm" / f"analysis_check_{platform.system().lower()}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(platform=platform.platform(), python=platform.python_version(), eval_code=A.eval_code(),
                                 fit_code=C.fit_code(), deep_code=CDL.code_hash(), commit=git("rev-parse", "--short", "HEAD"),
                                 dirty=bool(git("status", "--porcelain", "--", "src", "tools")), n_checks=len(OUT), all_ok=ok,
                                 checks=OUT), indent=1), encoding="utf-8", newline="\n")
    print(f"{sum(v['ok'] for v in OUT.values())} of {len(OUT)} checks passed -> {f.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
