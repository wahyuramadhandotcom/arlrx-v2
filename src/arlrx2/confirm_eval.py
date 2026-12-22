"""Stage 5 evaluation: registered hypotheses, comparators and descriptive tables (D26).

Nothing is fitted here except the gates, which use validation rows only, exactly as in
Stage 3 (`ablation_eval.gate_weights`, unchanged). Differences from the Stage 3 evaluation:

  * job plan of the confirmation (`confirm.resolve`, `confirm.applicable`): B-noclosure has
    its own job where closures exist (IRPD, SPR); B-ets and the ETS line do not exist on DFF;
  * one extra row, the earlier pre-registered rule of Study 1 applied to the published hybrid
    (`F000-sa_main`: the job of F000 with the gate of Study 1);
  * seasonal naive: DFF the value 52 weeks earlier; IRPD and SPR the median of series x day of
    week on training + validation (these datasets have no promotion key); a missing value is
    replaced by the series median, then by the panel median, both on training + validation;
  * every comparison of two forecasts is paired series by series (`paired`);
  * complementary metrics, secondary and descriptive (D29): the same comparisons by mean
    absolute error (mean over series of log(MAE_a / MAE_b), i.e. the log ratio of the geometric
    means of the series MASE, and the ratio of panel MAE), and the bias of every forecast
    (mean error = mean of forecast minus outcome, and relative bias = sum of forecast minus
    outcome over the sum of outcomes, in %), on the original scale with the outcome rules below.

Outcome of a forecast: as in Stage 3 (`ablation_eval.final`): clipped at 0, planned closures
set to 0, original scale, all test rows of the cell.

Statistic of forecast a against forecast b in one cell: the mean over series of
log(RMSE_a / RMSE_b) on the test rows, i.e. the log of the ratio of the geometric means of
the series RMSSE (the scale of a series cancels; `log_ratio` of Stage 3). A series without
test rows, or with zero error under one of the two forecasts, has no defined ratio: it is left
out of that comparison on both sides and counted (`n_undefined`). Statistic of a dataset: the
mean of the cell statistics over the primary split and the four rolling origins (D15);
sensitivity analysis: the primary split alone.

Bootstrap: two-way over series and blocks of 7 days (4 weeks for weekly data), N_BOOT
replicates, seed SEED_BOOT (`ablation_eval.draws`). The series weights depend only on the
number of series and the seed, so the five splits of a dataset share them and a series is one
unit; every comparison within a cell uses the same draws.

Registered tests (D26), per dataset of PRIMARY. Statistic of the full model against the
comparator; negative = full model more accurate:
    H1  against LightGBM with the same inputs (row S-direct)                   bound 0
    H2  against the full model with the published linear first stage (B-linear) bound 0
    H3  against the full model with the per-series scalar gate (A-scalar),
        non-inferiority                                                         bound log(1.005)
One-sided bootstrap p value: the share of replicates at or above the bound; a replicate in
which no series has a defined ratio counts as at or above the bound (conservative). Holm's step-down
procedure over the nine tests (3 hypotheses x 3 datasets) at ALPHA: a test is supported if its
Holm-adjusted p value is at most ALPHA. Without the correction this equals the condition that
the one-sided upper limit (`upper_limit`) lies below the bound.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import ablation_eval as E
from . import confirm as C
from . import confirm_deep as CDL
from . import deep as D
from .ablation import FACTORIAL, training_key
from .ablation_fit import JobStore, NotApplicable, filled, job_name, stage1_rows
from .splits import SPLITS, Cell

N_BOOT, SEED_BOOT, ALPHA = 2000, 20261221, 0.05
NI_MARGIN = float(np.log(1.005))                    # H3: non-inferiority bound, log scale
HARM = E.HARM                                       # "more than 2 % worse than its own first stage"
PRIMARY = ("dff", "irpd", "spr")                    # datasets of the registered tests
SECONDARY = ("spr_pandemic",)                       # component B under a real level shift (D21e)
REFERENCE = "full"
HYPOTHESES = {
    "H1": dict(comparator="S-direct", bound=0.0,
               text="the full model is more accurate than LightGBM with the same inputs"),
    "H2": dict(comparator="B-linear", bound=0.0,
               text="the adaptive first stage is more accurate than the published linear first stage"),
    "H3": dict(comparator="A-scalar", bound=NI_MARGIN,
               text="the evidence-weighted gate is not less accurate than the per-series scalar gate by more than 0.5 %"),
}
ANALYSES = {"decisive": SPLITS, "primary split only": ("primary",)}
EXTRA_CONFIGS = {"F000-sa_main": dict(FACTORIAL["F000"], gate="sa_main")}
TREE_LINES = {"LightGBM, same inputs": "none__lightgbm__v2__direct", "XGBoost, same inputs": "none__xgboost__v2__direct",
              "LightGBM, same inputs, refitted every 91 days": "none__lightgbm__v2__refit91"}
STAGE1_LINES = {"Stage one alone, published linear": "linear", "Stage one alone, published structural": "structural",
                "ETS": "ets"}
DEEP_NAMES = {"tide": "TiDE", "nhits": "N-HiTS", "lstm": "LSTM", "chronos": "Chronos-3-mini, zero-shot"}
REF_LABEL = {"full": "full model", "S-direct": "LightGBM, same inputs"}
SECONDARY_PAIRS = (("full", "B-linear"), ("full", "B-structural"), ("full", "B-ets"), ("full", "B-nodiscount"),
                   ("full", "B-frozen"), ("full", "S-direct"),
                   ("S-stage1only", "Stage one alone, published linear"),
                   ("S-stage1only", "Stage one alone, published structural"), ("S-stage1only", "ETS"))


def configurations() -> Dict[str, Dict]:
    out = E.configurations()
    out.update(EXTRA_CONFIGS)
    return out


def pct(x) -> float:
    return float((np.exp(x) - 1) * 100)


def abs_cells(cell: Cell, pred, rows: Optional[np.ndarray] = None) -> np.ndarray:
    """Absolute error summed by series x block (U x B), as `ablation_eval.sse_cells` for squares."""
    t, u = cell.t[cell.te], cell.u[cell.te]
    e = np.abs(cell.inverse(cell.y[cell.te]) - E.final(cell, pred))
    b = (t - cell.panel.i_test) // cell.block
    U, B = cell.panel.shape[1], int(b.max()) + 1
    w = e if rows is None else np.where(rows, e, 0.0)
    return np.bincount(u * B + b, w, minlength=U * B).reshape(U, B)


def bias(cell: Cell, pred, rows: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Mean error (forecast minus outcome; positive = over-forecast) and relative bias in %."""
    y, f = cell.inverse(cell.y[cell.te]), E.final(cell, pred)
    m = np.ones(len(y), bool) if rows is None else rows
    d, tot = (f - y)[m], float(np.sum(y[m]))
    return dict(mean_error=float(d.mean()) if len(d) else np.nan, rel_bias_pct=float(100 * d.sum() / tot) if tot > 0 else np.nan)


def mae_pair(Aa, Ab, N, wu, wb) -> Dict:
    """a against b by absolute error: `paired` on absolute-error sums returns half the log
    ratio, so the statistics are doubled (log MAE ratio per series and of the panel)."""
    r = paired(Aa, Ab, N, wu, wb)
    return dict(geo=2 * r["geo"], panel=2 * r["panel"], geo_r=2 * r["geo_r"], panel_r=2 * r["panel_r"])


# ----------------------------------------------------------------------- forecasts
def cell_forecasts(cell: Cell, store: JobStore, cache, ets_jobs: int = 1):
    """Test forecasts (model scale) and own first stage of every configuration, with the job
    plan of the confirmation. Returns ({config: (forecast, own first stage)}, gate rows)."""
    te, y0, out, gates = cell.te, {}, {}, []
    cf = configurations()

    def s1(kind):
        p1, p2 = stage1_rows(cell, kind, cache, ets_jobs)
        if kind not in y0:
            y0[kind] = filled(cell, p2)[te]
        return p1, p2, y0[kind]

    by_job: Dict[tuple, List[str]] = {}
    for name, c in cf.items():
        if c["mode"] == "none":
            f = s1("adaptive")[2]
            out[name] = (f, f)
        elif C.applicable(training_key(c), cell.name):
            by_job.setdefault((job_name(C.resolve(training_key(c), cell.name)), c["seeds"]), []).append(name)
    for (job, seeds), names in by_job.items():
        z = store.load(cell.name, cell.split, job)
        val, test = z["val"][:seeds].mean(0, dtype=float), z["test"][:seeds].mean(0, dtype=float)
        if z["meta"]["mode"] in ("feature", "direct"):
            for n in names:
                out[n] = (test, s1("adaptive")[2])
            continue
        p1, p2, base = s1(job.split("__")[0])
        G = E.gate_weights(cell, p1, p2, val, test, [cf[n]["gate"] for n in names])
        for n in names:
            g = G[cf[n]["gate"]]
            out[n] = (base + g["rows"] * test, base)
            w = g["series"]
            gates.append(dict(dataset=cell.name, split=cell.split, config=n, gate=cf[n]["gate"], n_series=len(w),
                              w_mean=float(np.nanmean(w)), w_median=float(np.nanmedian(w)), share_w0=float(np.mean(w == 0)),
                              share_w1=float(np.mean(w == 1)), **g["info"]))
    return {n: out[n] for n in cf if n in out}, gates


def seasonal_naive(cell: Cell) -> np.ndarray:
    """Test forecasts on the model scale (see the module docstring)."""
    te, tv = cell.te, ~cell.te
    u_te, t_te = cell.u[te], cell.t[te]
    y_tv = pd.Series(cell.y[tv])
    series_med = y_tv.groupby(cell.u[tv]).median().reindex(u_te).to_numpy(float)
    if cell.panel.freq == "W":
        lag = t_te - 52
        v = np.full(len(t_te), np.nan)
        ok = lag >= 0
        v[ok] = cell.panel.Y[lag[ok], u_te[ok]]
    else:
        dow = np.asarray(cell.panel.dates()[cell.t].dayofweek)
        m = y_tv.groupby([cell.u[tv], dow[tv]]).median()
        v = m.reindex(pd.MultiIndex.from_arrays([u_te, dow[te]])).to_numpy(float)
    v = np.where(np.isfinite(v), v, series_med)
    return np.where(np.isfinite(v), v, float(np.median(cell.y[tv])))


def chronos_parts(cell: Cell) -> int:
    return int(np.ceil(len(D.test_index(cell, D.chronos_sample(cell))) / D.CHUNK))


def deep_lines(cell: Cell, ds: D.DeepStore) -> Dict[str, tuple]:
    """Finished deep-learning comparators of a primary cell: {name: (positions, forecasts, references)}."""
    n, out = int(cell.te.sum()), {}
    for m in CDL.MODELS.get(cell.name, ()):
        if m == "chronos":
            k = chronos_parts(cell)
            if k and all(ds.has(cell.name, f"chronos_part{i}") for i in range(k)):
                z = [ds.load(cell.name, f"chronos_part{i}") for i in range(k)]
                out[DEEP_NAMES[m]] = (np.concatenate([a["pos"] for a in z]).astype(int),
                                      np.concatenate([a["forecast"] for a in z]).astype(float), ("full", "S-direct"))
            continue
        names = [f"{m}_seed{s}" for s in D.SEEDS]
        if all(ds.has(cell.name, j) for j in names):
            out[DEEP_NAMES[m]] = (np.arange(n), np.mean([ds.load(cell.name, j)["forecast"] for j in names], axis=0, dtype=float),
                                  ("full", "S-direct"))
    return out


def reference_lines(cell: Cell, store: JobStore, cache, fc: Mapping[str, tuple], deep: Optional[D.DeepStore] = None,
                    ets_jobs: int = 1) -> Dict[str, tuple]:
    """{name: (positions among the test rows, forecasts, references)} of every comparator line."""
    allpos, out = np.arange(int(cell.te.sum())), {}
    plan = C.plan(cell.name, cell.split)
    for name, j in TREE_LINES.items():
        if j in plan:
            out[name] = (allpos, store.load(cell.name, cell.split, j)["test"].mean(0, dtype=float), ("full",))
    out["AR-LRX (published)"] = (allpos, fc["F000"][0], ("full",))
    out["AR-LRX, earlier pre-registered rule"] = (allpos, fc["F000-sa_main"][0], ("full",))
    for name, kind in STAGE1_LINES.items():
        if not C.applicable((kind,), cell.name):
            continue
        try:
            out[name] = (allpos, filled(cell, stage1_rows(cell, kind, cache, ets_jobs)[1])[cell.te], ("full",))
        except NotApplicable:
            pass
    out["Seasonal naive"] = (allpos, seasonal_naive(cell), ("full",))
    if deep is not None and cell.split == "primary":
        out.update(deep_lines(cell, deep))
    return out


# -------------------------------------------------------------------- comparisons
def paired(Ea, Eb, N, wu, wb) -> Dict:
    """a against b on the log scale: mean log series RMSE ratio ('geo') and log panel RMSE
    ratio ('panel'), point and replicates. Ea, Eb, N: series x block (same rows)."""
    has = N.sum(1) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 0.5 * (np.log(Ea.sum(1)) - np.log(Eb.sum(1)))
        ok = has & np.isfinite(d)
        Sa, Sb = Ea @ wb.T, Eb @ wb.T                                    # U x R
        dr = 0.5 * (np.log(Sa) - np.log(Sb))
        okr = np.isfinite(dr) & has[:, None]
        geo_r = np.einsum("ru,ur->r", wu, np.where(okr, dr, 0.0)) / np.einsum("ru,ur->r", wu, okr.astype(float))
        panel_r = 0.5 * (np.log(np.einsum("ru,ur->r", wu, Sa)) - np.log(np.einsum("ru,ur->r", wu, Sb)))
        panel = 0.5 * float(np.log(Ea[has].sum() / Eb[has].sum()))
    return dict(geo=float(d[ok].mean()) if ok.any() else np.nan, panel=panel, geo_r=geo_r, panel_r=panel_r,
                n_series=int(ok.sum()), n_undefined=int((has & ~ok).sum()), n_better=int((d[ok] < 0).sum()))


def _lim(x, lo=2.5, hi=97.5) -> Tuple[float, float]:
    return pct(np.nanpercentile(x, lo)), pct(np.nanpercentile(x, hi))


def evaluate_cell(cell: Cell, fc: Mapping[str, tuple], lines: Mapping[str, tuple], n_boot: int = N_BOOT,
                  seed: int = SEED_BOOT) -> Dict:
    """Tables of one cell and the replicates of every configuration against the full model."""
    N = E.counts(cell)
    wu, wb = E.draws(*N.shape, n_boot=n_boot, seed=seed)
    n_te = int(cell.te.sum())
    SSE = {n: E.sse_cells(cell, f) for n, (f, _) in fc.items()}
    ABS = {n: abs_cells(cell, f) for n, (f, _) in fc.items()}
    key = dict(dataset=cell.name, split=cell.split)
    cells, reps = [], {}
    for n, (f, own) in fc.items():
        r = paired(SSE[n], SSE[REFERENCE], N, wu, wb)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.sqrt(SSE[n].sum(1) / E.sse_cells(cell, own).sum(1))
            lq = np.log(q)
        h = (N.sum(1) > 0) & np.isfinite(q)
        g = h & np.isfinite(lq)
        ra = mae_pair(ABS[n], ABS[REFERENCE], N, wu, wb)
        cells.append(dict(**key, config=n, panel_rmse=float(np.sqrt(SSE[n].sum() / N.sum())), log_panel_ratio=r["panel"],
                          panel_vs_full_pct=pct(r["panel"]), panel_lo=_lim(r["panel_r"])[0], panel_hi=_lim(r["panel_r"])[1],
                          log_ratio=r["geo"], geo_vs_full_pct=pct(r["geo"]), geo_lo=_lim(r["geo_r"])[0], geo_hi=_lim(r["geo_r"])[1],
                          n_series=r["n_series"], n_undefined=r["n_undefined"], n_harmed=int((q[h] > HARM).sum()),
                          worst_vs_own_s1_pct=float((q[h].max() - 1) * 100) if h.any() else np.nan,
                          geo_vs_own_s1_pct=pct(lq[g].mean()) if g.any() else np.nan,
                          mae_geo_vs_full_pct=pct(ra["geo"]), mae_geo_lo=_lim(ra["geo_r"])[0], mae_geo_hi=_lim(ra["geo_r"])[1],
                          mae_panel_vs_full_pct=pct(ra["panel"]), **bias(cell, f)))
        reps[n] = (r["panel_r"].astype(np.float32), r["geo_r"].astype(np.float32))

    src = {n: (None, f) for n, (f, _) in fc.items()}
    src.update({n: (pos, f) for n, (pos, f, _) in lines.items()})

    def masked(name):
        pos, f = src[name]
        m = np.ones(n_te, bool)
        if pos is None:
            return m, f
        m[:] = False
        m[pos] = True
        p = np.zeros(n_te)
        p[pos] = f
        return m, p

    comp = []
    for name, (_, _, refs) in lines.items():
        m, p = masked(name)
        Nm, Ec = E.counts(cell, m), E.sse_cells(cell, p, m)
        for rn in refs:
            Er = E.sse_cells(cell, fc[rn][0], m)
            r = paired(Er, Ec, Nm, wu, wb)
            ra = mae_pair(abs_cells(cell, fc[rn][0], m), abs_cells(cell, p, m), Nm, wu, wb)
            bc, br = bias(cell, p, m), bias(cell, fc[rn][0], m)
            comp.append(dict(**key, comparator=name, reference=REF_LABEL[rn], rows_covered=float(m.mean()), n_series=r["n_series"],
                             n_undefined=r["n_undefined"], comparator_panel_rmse=float(np.sqrt(Ec.sum() / Nm.sum())),
                             reference_panel_rmse=float(np.sqrt(Er.sum() / Nm.sum())), ref_vs_it_panel_pct=pct(r["panel"]),
                             panel_lo=_lim(r["panel_r"])[0], panel_hi=_lim(r["panel_r"])[1], ref_vs_it_geo_pct=pct(r["geo"]),
                             geo_lo=_lim(r["geo_r"])[0], geo_hi=_lim(r["geo_r"])[1], n_ref_better=r["n_better"],
                             ref_vs_it_mae_geo_pct=pct(ra["geo"]), mae_geo_lo=_lim(ra["geo_r"])[0], mae_geo_hi=_lim(ra["geo_r"])[1],
                             ref_vs_it_mae_panel_pct=pct(ra["panel"]), comparator_rel_bias_pct=bc["rel_bias_pct"],
                             reference_rel_bias_pct=br["rel_bias_pct"]))

    pairs = []
    for a, b in SECONDARY_PAIRS:
        if a not in src or b not in src:
            continue
        (ma, pa), (mb, pb) = masked(a), masked(b)
        m = ma & mb
        Nm = E.counts(cell, m)
        r = paired(E.sse_cells(cell, pa, m), E.sse_cells(cell, pb, m), Nm, wu, wb)
        pairs.append(dict(**key, model=a, against=b, n_series=r["n_series"], n_undefined=r["n_undefined"],
                          geo_pct=pct(r["geo"]), geo_lo=_lim(r["geo_r"])[0], geo_hi=_lim(r["geo_r"])[1],
                          panel_pct=pct(r["panel"]), panel_lo=_lim(r["panel_r"])[0], panel_hi=_lim(r["panel_r"])[1],
                          n_model_better=r["n_better"]))
    return dict(cells=pd.DataFrame(cells), comparators=pd.DataFrame(comp), pairs=pd.DataFrame(pairs), reps=reps)


# ------------------------------------------------------------------ registered tests
def upper_limit(rep, alpha: float = ALPHA) -> float:
    """One-sided upper limit: the order statistic x_(k), k = R - floor(alpha R), so that
    x_(k) < bound exactly when the share of replicates >= bound is at most alpha."""
    x = np.sort(np.asarray(rep, float))
    return float(x[len(x) - int(np.floor(alpha * len(x))) - 1])


def holm(p) -> np.ndarray:
    """Holm-adjusted p values (step-down, monotone, capped at 1)."""
    p = np.asarray(p, float)
    m, o = len(p), np.argsort(p, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def claim(n_supported: int, n_datasets: int = len(PRIMARY)) -> str:
    """Wording of the claim for one hypothesis (D26b): general only if supported on every dataset."""
    if n_supported == n_datasets:
        return "general: supported on every confirmation dataset"
    if n_supported == 0:
        return "not supported on any confirmation dataset"
    return f"limited: supported on {n_supported} of {n_datasets} datasets; reported per dataset, no general claim"


def conservative(rep) -> np.ndarray:
    """Replicates without a defined statistic count against the hypothesis (+inf)."""
    rep = np.asarray(rep, float)
    return np.where(np.isfinite(rep), rep, np.inf)


def tests(points: pd.DataFrame, reps: Mapping[tuple, Mapping[str, tuple]], analysis: str = "decisive",
          datasets: Sequence[str] = PRIMARY, alpha: float = ALPHA) -> pd.DataFrame:
    """The registered tests of one analysis; Holm's procedure only when all tests are complete.
    `reps[dataset, split][config]` = (panel, geo) replicates of config against the full model."""
    splits = ANALYSES[analysis]
    P = points.set_index(["dataset", "split", "config"])
    rows = []
    for h, spec in HYPOTHESES.items():
        c, b = spec["comparator"], spec["bound"]
        for ds in datasets:
            have = [s for s in splits if (ds, s) in reps and c in reps[ds, s]]
            row = dict(analysis=analysis, hypothesis=h, dataset=ds, comparator=c, bound_pct=pct(b), n_splits=len(have),
                       complete=len(have) == len(splits))
            if row["complete"]:
                est = -float(np.mean([P.loc[(ds, s, c), "log_ratio"] for s in splits]))
                raw = -np.mean([np.asarray(reps[ds, s][c][1], float) for s in splits], axis=0)
                rep = conservative(raw)
                up = upper_limit(rep, alpha)
                p = float(np.mean(rep >= b))
                row.update(estimate_pct=pct(est), upper_pct=pct(up), lo95_pct=_lim(raw)[0], hi95_pct=_lim(raw)[1],
                           p_one_sided=p, below_bound=bool(up < b), n_rep_undefined=int((~np.isfinite(raw)).sum()),
                           n_series_min=int(min(P.loc[(ds, s, c), "n_series"] for s in splits)),
                           n_undefined_max=int(max(P.loc[(ds, s, c), "n_undefined"] for s in splits)))
            rows.append(row)
    df = pd.DataFrame(rows)
    if len(df) and df.complete.all():
        df["p_holm"] = holm(df.p_one_sided.to_numpy())
        df["supported"] = df.p_holm <= alpha
    else:
        df["p_holm"], df["supported"] = np.nan, None
    return df


def tests_by_split(points: pd.DataFrame, reps: Mapping[tuple, Mapping[str, tuple]]) -> pd.DataFrame:
    """Statistic of every registered comparison in every cell (descriptive)."""
    rows = []
    for (ds, sp), r in reps.items():
        for h, spec in HYPOTHESES.items():
            c = spec["comparator"]
            if c not in r:
                continue
            x = -np.asarray(r[c][1], float)
            p = points[(points.dataset == ds) & (points.split == sp) & (points.config == c)].iloc[0]
            rows.append(dict(hypothesis=h, dataset=ds, split=sp, estimate_pct=pct(-p.log_ratio), lo95_pct=_lim(x)[0],
                             hi95_pct=_lim(x)[1], upper_pct=pct(upper_limit(conservative(x))), n_series=int(p.n_series),
                             n_undefined=int(p.n_undefined)))
    return pd.DataFrame(rows)


def factor_table(points: pd.DataFrame, reps: Mapping[tuple, Mapping[str, tuple]]) -> pd.DataFrame:
    """Effects of A, B, C per dataset (mean over its splits). The contrasts sum to zero, so they
    are computed on the statistics against the full model."""
    nm, out = E.factorial_names(), []
    P = points.set_index(["dataset", "split", "config"])
    for ds in dict.fromkeys(d for d, _ in reps):
        sp = [s for d, s in reps if d == ds]
        if not all(c in reps[ds, s] for s in sp for c in nm.values()):
            continue
        for j, (metric, col) in enumerate((("panel_rmse", "log_panel_ratio"), ("geo_rmsse", "log_ratio"))):
            val = {f: np.mean([P.loc[(ds, s, c), col] for s in sp]) for f, c in nm.items()}
            rep = {f: np.mean([np.asarray(reps[ds, s][c][j], float) for s in sp], axis=0) for f, c in nm.items()}
            e, r = E.effects(val), E.effects(rep)
            out += [dict(dataset=ds, metric=metric, effect=k, n_splits=len(sp), effect_pct=pct(e[k]), lo=_lim(r[k])[0],
                         hi=_lim(r[k])[1]) for k in E.EFFECTS]
    return pd.DataFrame(out)


# ----------------------------------------------------------------------- completeness
def tree_status(root: Path) -> Dict:
    """Jobs of the registered plan: done with the code now in src/, missing, or of other code."""
    store, code = JobStore(root), C.fit_code()
    out = dict(code=code, expected=0, done=0, missing=[], stale=[])
    for ds in C.DATASETS:
        for sp in C.splits_of(ds):
            for j in C.plan(ds, sp):
                out["expected"] += 1
                m = store.meta(ds, sp, j)
                if m is None:
                    out["missing"].append(f"{ds}/{sp}/{j}")
                elif m.get("code") != code:
                    out["stale"].append(f"{ds}/{sp}/{j}")
                else:
                    out["done"] += 1
    return out


def deep_status(root: Path) -> Dict:
    """Deep-learning jobs of the registered plan (Chronos: every stored piece; the number of
    pieces is in the meta data of the first one)."""
    store, code = D.DeepStore(root), CDL.code_hash()
    out = dict(code=code, expected=0, done=0, missing=[], stale=[])
    for ds in CDL.DATASETS:
        for m in CDL.MODELS[ds]:
            if m == "chronos":
                if not store.has(ds, "chronos_part0"):
                    names = ["chronos_part0"]
                else:
                    names = [f"chronos_part{i}" for i in range(int(store.load(ds, "chronos_part0")["meta"]["parts"]))]
            else:
                names = [f"{m}_select"] + [f"{m}_seed{s}" for s in D.SEEDS]
            for j in names:
                out["expected"] += 1
                if not store.has(ds, j):
                    out["missing"].append(f"{ds}/{j}")
                elif store.load(ds, j)["meta"].get("confirm_code") != code:
                    out["stale"].append(f"{ds}/{j}")
                else:
                    out["done"] += 1
    return out


__all__ = ["ALPHA", "HYPOTHESES", "N_BOOT", "NI_MARGIN", "PRIMARY", "SECONDARY", "SEED_BOOT", "abs_cells", "bias", "cell_forecasts", "claim",
           "configurations", "conservative", "mae_pair",
           "deep_lines", "deep_status", "evaluate_cell", "factor_table", "holm", "paired", "reference_lines", "seasonal_naive",
           "tests", "tests_by_split", "tree_status", "upper_limit"]
