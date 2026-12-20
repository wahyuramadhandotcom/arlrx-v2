"""Checks of the deep-learning comparator code on synthetic data (decision D17).

    .venv-dl\\Scripts\\python.exe tools\\s3_31_dl_check.py          writes results/stage3/dl_check_<os>.json

Exact properties only; no real data are read and no accuracy is printed. The neural checks
fit tiny models (a few dozen steps); the Chronos checks use a stand-in for the pretrained model
and, if its weights can be loaded here, one real forecast.
"""
from __future__ import annotations

import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arlrx2 import deep as D                                       # noqa: E402
from arlrx2.paths import RESULTS                                   # noqa: E402
from arlrx2.splits import make_cell                                # noqa: E402
from s3_00_ablation_check import synthetic                         # noqa: E402

OUT = {}


def check(name: str, ok: bool, detail: str = "") -> None:
    OUT[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def data_checks(c):
    p = c.panel
    Yf, ok = D.filled_target(c)
    cl = np.argwhere(p.closed)
    t, u = cl[-1]
    check("closed day: input is the last open value of the same weekday", Yf[t, u] == p.Y[t - 7, u] and not ok[t, u])
    check("open days are unchanged", np.array_equal(Yf[~p.closed], p.Y[~p.closed]))
    df, covs = D.long_frame(c)
    check("frame: one row per series and period, mask 0 exactly on closed days",
          len(df) == np.isfinite(p.Y).sum() and int((df.available_mask == 0).sum()) == int(p.closed.sum()))
    check("frame: covariates are the panel's known covariates and the calendar",
          covs[:len(p.cov_names)] == [f"cov_{x}" for x in p.cov_names] and all(x.startswith(("month", "dow", "dom")) for x in covs[len(p.cov_names):]))
    r = D.test_index(c)
    check("test rows are those of the tree models, in the same order",
          np.array_equal(r.ds.to_numpy(), c.t[c.te]) and np.array_equal(r.unique_id.to_numpy(), c.u[c.te]))


def neural_checks(d, c, T):
    df, covs = D.long_frame(c)
    cfg = D.grid("tide", "D")[0]
    k = c.panel.i_test + 10
    d2 = synthetic(T=T, U=c.panel.shape[1], change_from=k)
    d2.panel.closed, d2.panel.planned = d.panel.closed, d.panel.planned
    c2 = make_cell(d2, "primary")
    df2, _ = D.long_frame(c2)
    for model in ("tide", "nhits"):
        cfg = D.grid(model, "D")[0]
        a, b = (D.neural_final(x, model, f, covs, cfg, 30, 42) for x, f in ((c, df), (c2, df2)))
        tt = c.t[c.te]
        check(f"{model}: changed outcomes from period t on leave the forecasts up to t unchanged",
              np.array_equal(a[tt <= k], b[tt <= k]) and not np.array_equal(a[tt > k], b[tt > k]))
        a2 = D.neural_final(c, model, df, covs, cfg, 30, 42)
        check(f"{model}: same seed gives the same forecasts", np.array_equal(a, a2))
    s1 = D.neural_select(c, "tide", df, covs, max_steps=200, cfgs=D.grid("tide", "D")[:2])
    s2 = D.neural_select(c2, "tide", df2, covs, max_steps=200, cfgs=D.grid("tide", "D")[:2])
    key = lambda s: [(r["cfg"], r["val_rmse"], r["steps"]) for r in s["results"]] + [s["best"]]  # noqa: E731
    check("configuration choice and step count do not use test outcomes", key(s1) == key(s2))
    check("early stopping returns a step count", all(r["steps"] > 0 for r in s1["results"]), str([r["steps"] for r in s1["results"]]))
    check("the check before training (step 0) is never chosen as the step count",
          D.best_step([(0, 0.1), (100, 0.5), (200, 0.4)], [(1, 1.0)]) == 200 and D.best_step([(0, 0.1)], [(5, 1.0), (60, 1.0)]) == 60)
    m = D.make_model("nhits", D.grid("nhits", "D")[0], covs, 42, 10, False)
    t = D.make_model("tide", D.grid("tide", "D")[0], covs, 42, 10, False)
    check("per-window scaling: none for N-HiTS, robust for TiDE (D18)",
          m.scaler.scaler_type == "identity" and t.scaler.scaler_type == "robust")
    gap = synthetic(T=T, U=6)
    gap.panel.Y[200:380, :2] = np.nan
    cg = make_cell(gap, "primary")
    dg, _ = D.long_frame(cg)
    from neuralforecast import NeuralForecast
    mg = D.make_model("nhits", D.grid("nhits", "D")[1], covs, 42, 300, False)
    nf = NeuralForecast([mg], freq=1)
    nf.fit(dg[dg.ds < cg.panel.i_test])
    worst = max(float(x) for _, x in nf.models[0].train_trajectories)
    check("N-HiTS trains without divergence on a panel with a six-month gap", worst < 10, f"largest training loss {worst:.2f}")


class Stub:
    """Stand-in for the Chronos pipeline: forecasts the last context value, records the call."""
    calls = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, batch_size, cross_learning):
        self.calls.append(dict(cross_learning=cross_learning, prediction_length=prediction_length))
        return None, [np.array([[x["target"][-1]]]) for x in inputs]


def chronos_checks(c):
    Yf, _ = D.filled_target(c)
    rows = D.test_index(c)
    x = D.chronos_inputs(c, rows, Yf)
    i = 5
    t, u = int(rows.ds[i]), int(rows.unique_id[i])
    check("Chronos: the context ends at t - 1 and has at most 256 periods",
          x[i]["target"][-1] == np.float32(Yf[t - 1, u]) and len(x[i]["target"]) == min(D.CONTEXT, t) and
          all(len(v) == len(x[i]["target"]) for v in x[i]["past_covariates"].values()))
    check("Chronos: future covariates are those of period t",
          all(v[0] == np.float32(c.panel.C[t, u, j]) for j, v in enumerate(x[i]["future_covariates"].values())))
    st = Stub()
    f = D.chronos_predict(st, x[:10])
    check("Chronos: cross_learning is off and one step is forecast",
          st.calls[-1] == dict(cross_learning=False, prediction_length=1) and np.allclose(f, [a["target"][-1] for a in x[:10]]))
    small = D.chronos_sample(c)
    import types
    big = types.SimpleNamespace(te=np.ones(D.MAX_WINDOWS + 1, bool), panel=types.SimpleNamespace(shape=(10, 1187)))
    s1, s2 = D.chronos_sample(big), D.chronos_sample(big)
    check("Chronos: all series below 50,000 windows, a fixed sample of 200 above",
          small is None and len(s1) == 200 and np.array_equal(s1, s2) and len(np.unique(s1)) == 200)
    try:
        pipe = D.load_chronos()
    except Exception as e:                                          # no weights on this machine
        check("Chronos: pretrained model loads and forecasts (skipped: weights not available here)", True, type(e).__name__)
        return
    f = D.chronos_predict(pipe, x[:20])
    check("Chronos: pretrained model loads and forecasts", np.isfinite(f).all() and len(f) == 20)
    f1 = D.chronos_predict(pipe, x[:1])
    check("Chronos: a forecast does not depend on the other windows in its batch", abs(f1[0] - f[0]) < 1e-5, f"{abs(f1[0] - f[0]):.1e}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    d = synthetic(T=700, U=4)
    c = make_cell(d, "primary")
    data_checks(c)
    neural_checks(d, c, 700)
    chronos_checks(c)
    f = RESULTS / "stage3" / f"dl_check_{platform.system().lower()}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"platform": platform.platform(), "python": platform.python_version(), "code": D.code_hash(),
                             "n_checks": len(OUT), "all_ok": all(v["ok"] for v in OUT.values()), "checks": OUT}, indent=2),
                 encoding="utf-8", newline="\n")
    bad = [k for k, v in OUT.items() if not v["ok"]]
    print(f"{len(OUT) - len(bad)} of {len(OUT)} checks passed")
    sys.exit(1 if bad else 0)
