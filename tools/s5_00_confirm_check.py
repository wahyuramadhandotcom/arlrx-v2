"""Checks of the confirmation runner (D25), on dummy archives only.

    python tools/s5_00_confirm_check.py           writes results/confirm/confirm_check_<os>.json

The dummy archives are those of tools/s4_00_confirmdata_check.py (documented layout, random
values). No file under data/confirm/ is opened and no accuracy is printed. The checks fit
small models with a tiny grid; the official runner refuses to start unless this file and
results/stage4/confirmdata_check_<os>.json show that every check passed with the code in
src/ and tools/.
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from arlrx2 import confirm as C                                       # noqa: E402
from arlrx2 import confirmdata as CD                                  # noqa: E402
from arlrx2 import splits as S                                        # noqa: E402
from arlrx2.ablation import distinct_trainings                        # noqa: E402
from arlrx2.panel import store_closures                               # noqa: E402
from arlrx2.paths import RESULTS                                      # noqa: E402
import s4_00_confirmdata_check as G                                   # noqa: E402

OUT = {}
TINY = {"lightgbm": [dict(n_estimators=n, num_leaves=l, learning_rate=0.1) for n in (10, 20) for l in (5, 9)],
        "xgboost": [dict(n_estimators=n, max_depth=d, learning_rate=0.1) for n in (10, 20) for d in (2, 3)]}
SEEDS2 = (42, 1)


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


def archives() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="arlrx2_s5_"))
    gen = tmp / "gen"
    gen.mkdir()
    shutil.copy(G.dummy_dff(gen, zero_rows=True), tmp / "wana_csv.zip")
    shutil.copy(G.dummy_irpd(gen), tmp / "irpd_v3.zip")
    shutil.copy(G.dummy_spr(gen), tmp / "data.zip")
    return tmp


def main() -> int:
    warnings.filterwarnings("ignore")
    src = archives()
    D = {n: C.load(n, src) for n in C.DATASETS}

    def bounds_ok():
        out = []
        for n, d in D.items():
            T = d.panel.shape[0]
            assert C.bounds(n, d.panel, "primary") == (d.panel.i_val, d.panel.i_test, T)
            if n == "spr_pandemic":
                assert C.splits_of(n) == ("primary",)
                for s in S.SPLITS[1:]:
                    try:
                        C.bounds(n, d.panel, s)
                        raise AssertionError("pandemic origin has rolling origins")
                    except ValueError:
                        pass
                continue
            te, va = CD.ORIGINS[n]
            for k in range(4):
                assert C.bounds(n, d.panel, f"roll{k}") == (T - k * te - te - va, T - k * te - te, T - k * te)
            out.append(f"{n} {te}/{va}")
        assert CD.ORIGINS == {"dff": (13, 26), "irpd": (42, 84), "spr": (42, 84)}
        return ", ".join(out)
    check("origins: DFF 13/26 weeks, IRPD and SPR 42/84 days, same definition as splits.bounds; pandemic: primary only", bounds_ok)

    def primary_equal():
        for n, d in D.items():
            a, b = C.make_cell(d, "primary"), S.make_cell(d, "primary")
            for f in ("t", "u", "y", "base", "tr", "va", "te", "open"):
                assert np.array_equal(getattr(a, f), getattr(b, f), equal_nan=f == "y"), (n, f)
            assert np.array_equal(a.full.closed, b.full.closed) and np.array_equal(a.full.planned, b.full.planned)
        return "4 of 4 datasets"
    check("primary split: the confirmation cell equals the cell of splits.make_cell", primary_equal)

    def closures_per_split():
        out = []
        for n in ("irpd", "spr"):
            d = D[n]
            for s in S.SPLITS:
                c = C.make_cell(d, s)
                p = d.panel
                ref = store_closures(np.expm1(p.Y), p.store, c.panel.i_val) & np.isfinite(p.Y)
                assert np.array_equal(c.full.closed, ref), (n, s)
                assert np.array_equal(c.open, ~ref[c.t, c.u])
            out.append(n)
        c = C.make_cell(D["dff"], "roll2")
        assert not c.full.closed.any()
        return "IRPD, SPR re-detected per split; DFF none"
    check("closed days are detected again with the training block of each split (IRPD, SPR)", closures_per_split)

    def cells_ok():
        n_cells = 0
        for n, d in D.items():
            for s in C.splits_of(n):
                c = C.make_cell(d, s)
                assert np.array_equal(c.tr.astype(int) + c.va + c.te, np.ones(len(c.t), int))
                assert c.t[c.tr].max() < c.panel.i_val <= c.t[c.va].min() and c.t[c.va].max() < c.panel.i_test <= c.t[c.te].min()
                assert c.t.max() == c.panel.shape[0] - 1 and np.isfinite(c.base).all()
                n_cells += 1
        assert n_cells == 16
        return f"{n_cells} cells"
    check("every cell: training, validation and test rows partition the rows; no row after the test block", cells_ok)

    def plan_ok():
        n_train = len(distinct_trainings())
        out = []
        for n in C.DATASETS:
            for s in C.splits_of(n):
                p = C.plan(n, s)
                assert len(p) == len(set(p)) and p[0] == "adaptive__lightgbm__v2__aug"
                assert ("none__lightgbm__v2__refit91" in p) == (s == "primary" and n != "spr_pandemic")
                assert ("adaptive_noclosure__lightgbm__v2__aug" in p) == CD.DETECT[n]
                assert "none__xgboost__v2__direct" in p and "linear__xgboost__v1__hybrid" in p
                assert ("ets__lightgbm__v2__aug" in p) == (n != "dff")
            out.append(f"{n} {len(C.plan(n, 'primary'))}")
        from arlrx2.ablation_fit import EXTRA, job_name
        want = {job_name(C.resolve(k, "irpd")) for k in distinct_trainings()} | {job_name(C.resolve(k, "irpd")) for k in EXTRA.values()}
        assert set(C.plan("irpd", "roll0")) == want, sorted(want ^ set(C.plan("irpd", "roll0")))
        return ", ".join(out) + f" (Stage 3 registry: {n_train} trainings)"
    check("job plan: every Stage 3 training, XGBoost, refit on the primary split only; B-noclosure where closures exist", plan_ok)

    def jobs_run():
        out, info = [], []
        for n, s in (("dff", "primary"), ("spr_pandemic", "primary"), ("irpd", "roll3")):
            c = C.make_cell(D[n], s)
            for j in C.plan(n, s):
                o = C.run_job(c, j, grids=TINY, seeds=SEEDS2, n_jobs=1)
                m = o["meta"]
                assert o["test"].shape == (2, int(c.te.sum())) and np.isfinite(o["test"]).all(), (n, j)
                assert o["val"].shape[1] == int(c.va.sum()) and np.isfinite(o["val"]).all(), (n, j)
                assert m["code"] == C.fit_code() and m["dataset"] == n and m["split"] == s
                info.append(m["n_s1_missing_test"])
            out.append(f"{n} {s}: {len(C.plan(n, s))} jobs")
        return "; ".join(out) + f"; test rows without a first-stage forecast: max {max(info)}"
    check("every job of the plan runs on three cells (tiny grid) and returns finite validation and test forecasts", jobs_run)

    def repeat_and_leak():
        d = D["dff"]
        c = C.make_cell(d, "primary")
        res = {}
        for j in ("adaptive__lightgbm__v2__aug", "none__lightgbm__v2__direct", "linear__xgboost__v1__hybrid",
                  "none__lightgbm__v2__refit91"):
            a = C.run_job(c, j, grids=TINY, seeds=SEEDS2, n_jobs=1)
            b = C.run_job(C.make_cell(d, "primary"), j, grids=TINY, seeds=SEEDS2, n_jobs=1)
            assert np.array_equal(a["test"], b["test"]) and np.array_equal(a["val"], b["val"]), j
            Y = d.panel.Y.copy()
            last = d.panel.shape[0] - 1
            Y[last] = Y[last] * 3 + 1
            d2 = dataclasses.replace(d, panel=dataclasses.replace(d.panel, Y=Y))
            c2 = C.make_cell(d2, "primary")
            e = C.run_job(c2, j, grids=TINY, seeds=SEEDS2, n_jobs=1)
            early = c.t[c.te] < last
            assert e["meta"]["params"] == a["meta"]["params"] and np.array_equal(e["val"], a["val"]), j
            assert np.allclose(e["test"][:, early], a["test"][:, early], atol=1e-6), j
            res[j] = int(early.sum())
        return f"{len(res)} jobs; forecasts of earlier test periods unchanged"
    check("same job twice gives identical forecasts; changing the last test period changes no choice and no earlier forecast",
          repeat_and_leak)

    def runner_end_to_end():
        py = sys.executable
        q = Path(tempfile.mkdtemp(prefix="arlrx2_s5run_"))
        cmd = [py, "-W", "ignore", str(ROOT / "tools" / "s5_10_confirm_run.py"), "--source", str(src), "--out", str(q), "--quick",
               "--dataset", "dff", "spr_pandemic", "--n-jobs", "1"]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        n = sum(len(C.plan(ds, s)) for ds in ("dff", "spr_pandemic") for s in C.splits_of(ds))
        log = (q / "run_log.csv").read_text(encoding="utf-8").strip().splitlines()
        assert len(log) == n + 1 and all(",ok," in x for x in log[1:])
        r2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert r2.returncode == 0 and "0 to run" in r2.stdout, r2.stdout
        r3 = subprocess.run(cmd[:-6] + ["--max-hours", "0", "--dataset", "irpd"], cwd=ROOT, capture_output=True, text=True)
        shutil.rmtree(q, ignore_errors=True)
        assert r3.returncode == 2, r3.stdout
        r4 = subprocess.run([py, str(ROOT / "tools" / "s5_10_confirm_run.py"), "--quick"], cwd=ROOT, capture_output=True, text=True)
        assert r4.returncode == 1
        return f"{n} jobs run, rerun finds 0 to run, time limit exit code 2"
    check("runner: smoke run on dummy archives, resumes without refitting, exit code 2 at the time limit", runner_end_to_end)

    def guard_runner():
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "s5_10_confirm_run.py"), "--dataset", "dff", "--max-hours", "1"],
                           cwd=ROOT, capture_output=True, text=True, env={**os.environ, "ARLRX2_FORCE_LOCK": "1"})
        assert r.returncode == 1
        msg = r.stdout + r.stderr
        assert ("ConfirmationLocked" in msg or "Confirmation data are locked" in msg or "stopped:" in msg
                or "FAILED" in msg), msg[-1500:]
        return "refused (" + ("guard" if "locked" in msg.lower() else "preconditions") + ")"
    check("runner without --source refuses while the data are locked", guard_runner)

    shutil.rmtree(src, ignore_errors=True)
    ok = all(v["ok"] for v in OUT.values())
    f = RESULTS / "confirm" / f"confirm_check_{platform.system().lower()}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(platform=platform.platform(), python=platform.python_version(), fit_code=C.fit_code(),
                                 commit=git("rev-parse", "--short", "HEAD"), dirty=bool(git("status", "--porcelain", "--", "src", "tools")),
                                 n_checks=len(OUT), all_ok=ok, checks=OUT), indent=1), encoding="utf-8", newline="\n")
    print(f"{sum(v['ok'] for v in OUT.values())} of {len(OUT)} checks passed -> {f.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
