"""Checks of the deep-learning comparators of the confirmation (D25), dummy data only.

    .venv-dl\\Scripts\\python.exe tools\\s5_31_dl_check.py          writes results/confirm/dl_check_<os>.json

Repeats the checks of tools/s3_31_dl_check.py at the current commit (synthetic panel; data
checks and Chronos checks on cells built from the dummy confirmation archives of
tools/s4_00_confirmdata_check.py) and adds the checks of the LSTM of SPR. No real data are
read and no accuracy is printed.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from arlrx2 import confirm as C                                    # noqa: E402
from arlrx2 import confirm_deep as CDL                             # noqa: E402
from arlrx2 import deep as D                                       # noqa: E402
from arlrx2.paths import RESULTS                                   # noqa: E402
from arlrx2.splits import make_cell                                # noqa: E402
import s3_31_dl_check as S31                                       # noqa: E402
import s4_00_confirmdata_check as G                                # noqa: E402
from s3_00_ablation_check import synthetic                         # noqa: E402

check, OUT = S31.check, S31.OUT


def git(*a) -> str:
    r = subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "?"


def dummy_cells():
    tmp = Path(tempfile.mkdtemp(prefix="arlrx2_s531_"))
    gen = tmp / "gen"
    gen.mkdir()
    shutil.copy(G.dummy_dff(gen, zero_rows=True), tmp / "wana_csv.zip")
    shutil.copy(G.dummy_irpd(gen), tmp / "irpd_v3.zip")
    shutil.copy(G.dummy_spr(gen), tmp / "data.zip")
    return tmp, {n: C.make_cell(C.load(n, tmp), "primary") for n in CDL.DATASETS}


def confirm_data_checks(cells):
    """The input rules of D17 on cells of the three confirmation datasets: recorded open
    periods unchanged; closed periods and periods without a record after the series start
    masked out of the loss and filled; nothing before the series start."""
    for n, c in cells.items():
        if n == "spr_pandemic":
            continue
        p = c.panel
        Yf, ok = D.filled_target(c)
        rec = np.isfinite(p.Y) & ~p.closed
        started = np.cumsum(np.isfinite(p.Y), axis=0) > 0
        df, covs = D.long_frame(c)
        frame = np.zeros(p.shape, bool)
        frame[df.ds.to_numpy(), df.unique_id.to_numpy()] = True
        mask = np.zeros(p.shape)
        mask[df.ds.to_numpy(), df.unique_id.to_numpy()] = df.available_mask.to_numpy()
        cal = ["month_sin", "month_cos"] + ([f"dow{k}" for k in range(6)] + ["dom"] if p.freq == "D" else [])
        r = D.test_index(c)
        check(f"{n}: recorded open periods enter unchanged, with mask 1",
              np.array_equal(Yf[rec], p.Y[rec]) and np.array_equal(ok, rec) and (mask[rec & frame] == 1).all())
        check(f"{n}: closed periods and periods without a record are masked (0) and filled; none before the series start",
              (mask[frame & ~rec] == 0).all() and not (frame & ~started).any() and np.isfinite(Yf[frame]).all(),
              f"{int((frame & ~rec).sum())} masked periods, {int((started & ~frame).sum())} started periods without an earlier open value")
        check(f"{n}: covariates are the panel's known covariates and the calendar; test rows are those of the tree models",
              covs == [f"cov_{x}" for x in p.cov_names] + cal and np.array_equal(r.ds.to_numpy(), c.t[c.te])
              and np.array_equal(r.unique_id.to_numpy(), c.u[c.te]))
    check("models: LSTM on SPR only; N-HiTS, TiDE and Chronos on DFF, IRPD and SPR; no deep model on the pandemic origin",
          CDL.MODELS == {"dff": ("tide", "nhits", "chronos"), "irpd": ("tide", "nhits", "chronos"), "spr": ("tide", "nhits", "lstm", "chronos")})
    check("weekly input lengths of the grid are 13 and 26 weeks", sorted({g["input_size"] for g in CDL.grid("tide", "W")}) == [13, 26])


def lstm_checks(d, c, T, spr):
    df, covs = D.long_frame(c)
    k = c.panel.i_test + 10
    d2 = synthetic(T=T, U=c.panel.shape[1], change_from=k)
    d2.panel.closed, d2.panel.planned = d.panel.closed, d.panel.planned
    c2 = make_cell(d2, "primary")
    df2, _ = D.long_frame(c2)
    cfg = CDL.grid("lstm", "D")[0]
    a, b = (CDL.neural_final(x, "lstm", f, covs, cfg, 30, 42) for x, f in ((c, df), (c2, df2)))
    tt = c.t[c.te]
    check("lstm: changed outcomes from period t on leave the forecasts up to t unchanged",
          np.array_equal(a[tt <= k], b[tt <= k]) and not np.array_equal(a[tt > k], b[tt > k]))
    check("lstm: same seed gives the same forecasts", np.array_equal(a, CDL.neural_final(c, "lstm", df, covs, cfg, 30, 42)))
    s1 = CDL.neural_select(c, "lstm", df, covs, max_steps=200, cfgs=CDL.grid("lstm", "D")[:2])
    s2 = CDL.neural_select(c2, "lstm", df2, covs, max_steps=200, cfgs=CDL.grid("lstm", "D")[:2])
    key = lambda s: [(r["cfg"], r["val_rmse"], r["steps"]) for r in s["results"]] + [s["best"]]  # noqa: E731
    check("lstm: configuration choice and step count do not use test outcomes", key(s1) == key(s2))
    m = CDL.make_model("lstm", cfg, covs, 42, 10, False)
    check("lstm: no per-window scaling, grid of 28 or 56 days x 64 or 128 units, one-step forecasts",
          m.scaler.scaler_type == "identity" and m.h == 1 and CDL.grid("lstm", "D") ==
          [dict(input_size=i, size=s) for i in (28, 56) for s in (64, 128)])
    dfs, covs_s = D.long_frame(spr)
    f = CDL.neural_final(spr, "lstm", dfs, covs_s, CDL.grid("lstm", "D")[1], 20, 42)
    check("lstm: runs on an SPR cell with its covariates and gives a finite forecast for every test row",
          len(f) == int(spr.te.sum()) and np.isfinite(f).all())


def runner_check(src):
    out = Path(tempfile.mkdtemp(prefix="arlrx2_s530_"))
    cmd = [sys.executable, "-W", "ignore", str(ROOT / "tools" / "s5_30_dl_run.py"), "--source", str(src), "--out", str(out),
           "--quick", "--dataset", "dff", "--models", "tide"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    n = len(list((out / "jobs" / "dff").glob("tide_*.npz")))
    r2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    r3 = subprocess.run(cmd + ["--max-hours", "0", "--dataset", "irpd"], cwd=ROOT, capture_output=True, text=True)
    r4 = subprocess.run([sys.executable, str(ROOT / "tools" / "s5_30_dl_run.py"), "--dataset", "dff", "--models", "tide"],
                        cwd=ROOT, capture_output=True, text=True, env={**os.environ, "ARLRX2_FORCE_LOCK": "1"})
    check("runner: smoke run on dummy DFF (TiDE), resumes without refitting, exit code 2 at the time limit, "
          "refuses the real data while they are locked",
          r.returncode == 0 and n == 6 and "0 jobs open" in r2.stdout and r3.returncode == 2 and r4.returncode == 1,
          f"{n} TiDE jobs; exit codes {r.returncode}, {r2.returncode}, {r3.returncode}, {r4.returncode}")
    shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    d = synthetic(T=700, U=4)
    c = make_cell(d, "primary")
    S31.data_checks(c)
    S31.neural_checks(d, c, 700)
    tmp, cells = dummy_cells()
    confirm_data_checks(cells)
    S31.chronos_checks(cells["irpd"])
    lstm_checks(d, c, 700, cells["spr"])
    runner_check(tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    f = RESULTS / "confirm" / f"dl_check_{platform.system().lower()}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"platform": platform.platform(), "python": platform.python_version(), "code": CDL.code_hash(),
                             "deep_code": D.code_hash(), "commit": git("rev-parse", "--short", "HEAD"),
                             "n_checks": len(OUT), "all_ok": all(v["ok"] for v in OUT.values()), "checks": OUT}, indent=2),
                 encoding="utf-8", newline="\n")
    bad = [k for k, v in OUT.items() if not v["ok"]]
    print(f"{len(OUT) - len(bad)} of {len(OUT)} checks passed -> {f.relative_to(ROOT)}")
    sys.exit(1 if bad else 0)
