"""Stage 3 evaluation: gates, outcomes, intervals, factorial effects and the freezing rule
(decisions D10, D12, D15). Nothing is fitted here except the gates, which use validation
rows only (`ewg_online`: also test rows of earlier blocks).

Outcome of a forecast: clipped at 0, planned closures set to 0, original scale. Per series:
RMSE on the test rows. The RMSSE ratio of two configurations equals their RMSE ratio,
because the scale of a series (one-step naive RMSE of its training block) cancels.

Intervals: two-way bootstrap over series and 7-day blocks (4 weeks for weekly data), 2,000
replicates, percentile limits. All configurations of a cell share the same draws, so
differences and factorial effects are paired. The series weights are also shared by the five
splits of a dataset, so an average over splits treats a series as one unit.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional

import numpy as np
import pandas as pd

from .ablation import FACTORIAL, ONE_OUT, training_key
from .ablation_fit import JobStore, applicable, filled, job_name, resolve, stage1_rows
from .gate import evidence_gate, online_gate
from .reference import sa_main_weights
from .splits import SPLITS, Cell

N_BOOT, SEED_BOOT = 2000, 20261217
HARM = 1.02                                     # "more than 2 % worse than stage one"
GAIN, LOSS = 0.995, 1.005                       # freezing rule 2
GROUPS = {"pharma_daily": "pharma", "pharma_weekly": "pharma", "m5": "m5", "rossmann": "rossmann", "favorita": "favorita"}
DATASET_GROUPS = ("pharma", "rossmann", "m5", "favorita")
HARM_GROUPS = ("pharma", "favorita")            # freezing rule 3


def configurations() -> Dict[str, Dict]:
    """Registry without duplicates: factorial rows equal to a one-factor row keep that name."""
    out = dict(ONE_OUT)
    for k, c in FACTORIAL.items():
        if c not in out.values():
            out[k] = c
    return out


def factorial_names() -> Dict[str, str]:
    cf = configurations()
    return {f: next(k for k, c in cf.items() if c == v) for f, v in FACTORIAL.items()}


# ------------------------------------------------------------------------------- gates
def _lookup(w, ids, series):
    """Weight of each row; 0 for a series without validation evidence."""
    i = np.clip(np.searchsorted(ids, series), 0, len(ids) - 1)
    return np.where(ids[i] == series, w[i], 0.0)


def gate_weights(cell: Cell, p1, p2, c_val, c_test, gates: Iterable[str]) -> Dict[str, Dict]:
    """{gate: {"rows": weight of every test row, "series": weight per series, ...}}."""
    va, te = cell.va, cell.te
    k, kt = (cell.open & np.isfinite(p1))[va], (cell.open & np.isfinite(p2))[te]
    y, s1 = cell.y[va][k], p1[va][k]
    u, t, c = cell.u[va][k], cell.t[va][k], np.asarray(c_val, float)[k]
    ue = cell.u[te]
    g = evidence_gate(y, s1, c, u, t, block=cell.block)
    out = {}
    for name in gates:
        info = {}
        if name == "ungated":
            w = np.ones(len(g.series))
            rows = np.ones(len(ue))
        elif name == "panel":
            w = np.full(len(g.series), g.w_panel)
            rows = np.full(len(ue), g.w_panel)
        elif name in ("scalar", "ewg", "ewg_no_pool", "sa_main"):
            if name == "scalar":
                w = g.w_scalar
            elif name == "ewg":
                w, info = g.w, dict(mu=g.mu, mu0=g.mu0, tau=g.tau, n_without_evidence=g.info["n_without_evidence"])
            elif name == "ewg_no_pool":
                w = evidence_gate(y, s1, c, u, t, block=cell.block, pool=False).w
            else:
                w = sa_main_weights(y, s1, c, cell.panel.ids[u], t, cell.block, g.w_scalar, cell.panel.ids[g.series])
            rows = _lookup(w, g.series, ue)
        elif name == "ewg_online":
            cat = lambda a, b: np.concatenate([a, b])  # noqa: E731
            wo = online_gate(cat(y, cell.y[te][kt]), cat(s1, p2[te][kt]), cat(c, np.asarray(c_test, float)[kt]),
                             cat(u, ue[kt]), cat(t, cell.t[te][kt]), cell.panel.i_test, block=cell.block)[len(y):]
            rows = _lookup(g.w, g.series, ue)            # closed days: validation weight, outcome is not demand
            rows[kt] = wo
            U = cell.panel.shape[1]
            w = (np.bincount(ue, rows, minlength=U) / np.maximum(np.bincount(ue, minlength=U), 1))[g.series]
        else:
            raise ValueError(name)
        out[name] = dict(rows=rows, series=w, info=info)
    return out


# ---------------------------------------------------------------------------- outcomes
def final(cell: Cell, pred) -> np.ndarray:
    """Forecast on the original scale with the rules every model gets."""
    t, u = cell.t[cell.te], cell.u[cell.te]
    return np.where(cell.panel.planned[t, u], 0.0, cell.inverse(np.maximum(pred, 0.0)))


def sse_cells(cell: Cell, pred, rows: Optional[np.ndarray] = None) -> np.ndarray:
    """Squared error summed by series x block (U x B); `rows` = subset of the test rows."""
    t, u = cell.t[cell.te], cell.u[cell.te]
    e = (cell.inverse(cell.y[cell.te]) - final(cell, pred)) ** 2
    b = (t - cell.panel.i_test) // cell.block
    U, B = cell.panel.shape[1], int(b.max()) + 1
    k = u * B + b
    w = e if rows is None else np.where(rows, e, 0.0)
    return np.bincount(k, w, minlength=U * B).reshape(U, B)


def counts(cell: Cell, rows: Optional[np.ndarray] = None) -> np.ndarray:
    t, u = cell.t[cell.te], cell.u[cell.te]
    b = (t - cell.panel.i_test) // cell.block
    U, B = cell.panel.shape[1], int(b.max()) + 1
    return np.bincount(u * B + b, None if rows is None else rows.astype(float), minlength=U * B).reshape(U, B).astype(float)


def naive_scale(cell: Cell) -> np.ndarray:
    Y = cell.inverse(cell.panel.Y[: cell.panel.i_val])
    with np.errstate(all="ignore"):
        s = np.sqrt(np.nanmean(np.diff(Y, axis=0) ** 2, axis=0))
    return np.where(s > 0, s, np.nan)


def cell_forecasts(cell: Cell, store: JobStore, cache, ets_jobs: int = 1):
    """Test forecasts (model scale) and the own first stage of every configuration.
    Returns ({config: (forecast, own first stage)}, gate table rows)."""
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
        elif applicable(training_key(c), cell.name):
            by_job.setdefault((job_name(resolve(training_key(c), cell.name)), c["seeds"]), []).append(name)
    for (job, seeds), names in by_job.items():
        z = store.load(cell.name, cell.split, job)
        val, test = z["val"][:seeds].mean(0, dtype=float), z["test"][:seeds].mean(0, dtype=float)
        mode = z["meta"]["mode"]
        if mode in ("feature", "direct"):
            for n in names:
                out[n] = (test, s1("adaptive")[2])
            continue
        p1, p2, base = s1(job.split("__")[0])
        G = gate_weights(cell, p1, p2, val, test, [cf[n]["gate"] for n in names])
        for n in names:
            g = G[cf[n]["gate"]]
            out[n] = (base + g["rows"] * test, base)
            w = g["series"]
            gates.append(dict(dataset=cell.name, split=cell.split, config=n, gate=cf[n]["gate"], n_series=len(w), w_mean=float(np.nanmean(w)),
                              w_median=float(np.nanmedian(w)), share_w0=float(np.mean(w == 0)), share_w1=float(np.mean(w == 1)), **g["info"]))
    return {n: out[n] for n in cf if n in out}, gates


# --------------------------------------------------------------------------- intervals
def draws(U: int, B: int, n_boot: int = N_BOOT, seed: int = SEED_BOOT):
    """Series weights depend on U and the seed only, so they are shared across splits."""
    wu = np.random.default_rng(seed).multinomial(U, np.full(U, 1.0 / U), size=n_boot).astype(float)
    wb = np.random.default_rng([seed, B]).multinomial(B, np.full(B, 1.0 / B), size=n_boot).astype(float)
    return wu, wb


def replicate(E, N, wu, wb):
    """(log panel RMSE, mean log series RMSE) per replicate. E, N: U x B."""
    Sb, Nb = E @ wb.T, N @ wb.T                                   # U x R
    num, den = np.einsum("ru,ur->r", wu, Sb), np.einsum("ru,ur->r", wu, Nb)
    with np.errstate(divide="ignore", invalid="ignore"):
        l = 0.5 * np.log(Sb / Nb)
    ok = np.isfinite(l)
    w = wu.T * ok
    return 0.5 * np.log(num / den), np.where(ok, w * np.where(ok, l, 0.0), 0.0).sum(0) / w.sum(0)


def series_rmse(E, N):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(E.sum(1) / N.sum(1))


def pct(x) -> float:
    return float((np.exp(x) - 1) * 100)


def evaluate_cell(cell: Cell, fc: Mapping[str, tuple], n_boot: int = N_BOOT, reference: str = "full"):
    """Table (one row per configuration) and the replicates used for factor effects."""
    N = counts(cell)
    has = N.sum(1) > 0
    wu, wb = draws(*N.shape, n_boot=n_boot)
    scale = naive_scale(cell)
    S, reps = {}, {}
    for n, (f, own) in fc.items():
        E = sse_cells(cell, f)
        S[n] = (np.sqrt(E.sum() / N.sum()), series_rmse(E, N), series_rmse(sse_cells(cell, own), N))
        reps[n] = replicate(E, N, wu, wb)
    ref, rows = S[reference], []
    if not all(np.all(s[1][has] > 0) for s in S.values()):
        raise ValueError("a series has zero test error; the log ratio is not defined")
    for n, (pr, s, own) in S.items():
        l = np.log(s[has] / ref[1][has])
        dp, dg = reps[n][0] - reps[reference][0], reps[n][1] - reps[reference][1]
        q = s[has] / own[has]
        rows.append(dict(dataset=cell.name, split=cell.split, config=n, panel_rmse=pr, panel_vs_full_pct=pct(np.log(pr / ref[0])),
                         panel_lo=pct(np.percentile(dp, 2.5)), panel_hi=pct(np.percentile(dp, 97.5)), log_ratio=float(l.mean()),
                         geo_vs_full_pct=pct(l.mean()), geo_lo=pct(np.percentile(dg, 2.5)), geo_hi=pct(np.percentile(dg, 97.5)),
                         geo_rmsse=float(np.exp(np.nanmean(np.log(s[has] / scale[has])))), n_series=int(has.sum()),
                         n_harmed=int((q > HARM).sum()), worst_vs_own_s1_pct=float((q.max() - 1) * 100),
                         geo_vs_own_s1_pct=pct(np.mean(np.log(q)))))
    return pd.DataFrame(rows), reps


# -------------------------------------------------------------------- factorial effects
EFFECTS = {"A": (1, 0, 0), "B": (0, 1, 0), "C": (0, 0, 1), "AB": (1, 1, 0), "AC": (1, 0, 1), "BC": (0, 1, 1), "ABC": (1, 1, 1)}


def effect_contrast(effect: str) -> Dict[str, float]:
    """Weights of F000..F111. Main effect = mean(level 1) - mean(level 0); interactions with
    the usual +-1 coding and the same divisor (4)."""
    m = EFFECTS[effect]
    out = {}
    for f in FACTORIAL:
        lv = [int(x) for x in f[1:]]
        out[f] = float(np.prod([(1 if a else -1) for a, use in zip(lv, m) if use])) / 4.0
    return out


def effects(values: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """`values`: log RMSE of F000..F111 (scalars or replicate arrays)."""
    return {e: sum(w * np.asarray(values[f], float) for f, w in effect_contrast(e).items()) for e in EFFECTS}


def factor_table(cells: Dict[tuple, Dict[str, tuple]], points: pd.DataFrame) -> pd.DataFrame:
    """Effects per dataset (mean over its splits) on log panel RMSE and mean log RMSSE.
    `cells`: (dataset, split) -> replicates of `evaluate_cell`."""
    nm, out = factorial_names(), []
    for ds in dict.fromkeys(d for d, _ in cells):
        sp = [s for d, s in cells if d == ds]
        P = points[points.dataset == ds].set_index(["split", "config"])
        for j, (metric, col) in enumerate((("panel_rmse", None), ("geo_rmsse", "log_ratio"))):
            val = {f: np.mean([np.log(P.loc[(s, c), "panel_rmse"]) if col is None else P.loc[(s, c), col] for s in sp]) for f, c in nm.items()}
            rep = {f: np.mean([cells[ds, s][c][j] for s in sp], axis=0) for f, c in nm.items()}
            e, r = effects(val), effects(rep)
            out += [dict(dataset=ds, metric=metric, effect=k, n_splits=len(sp), effect_pct=pct(e[k]),
                         lo=pct(np.percentile(r[k], 2.5)), hi=pct(np.percentile(r[k], 97.5))) for k in EFFECTS]
    return pd.DataFrame(out)


# ----------------------------------------------------------------------- freezing rule
def scores(points: pd.DataFrame) -> pd.DataFrame:
    """Mean log RMSSE ratio per dataset group (splits first, then daily and weekly
    PharmaSales) and the score = mean over the four groups. NaN if any cell is missing."""
    p = points.pivot_table(index="config", columns=["dataset", "split"], values="log_ratio", dropna=False)
    h = points.pivot_table(index="config", columns=["dataset", "split"], values="n_harmed", dropna=False)
    full = pd.MultiIndex.from_product([GROUPS, SPLITS])
    p, h = p.reindex(columns=full), h.reindex(columns=full)
    ds = pd.DataFrame({d: p[d].mean(axis=1, skipna=False) for d in GROUPS})
    g = pd.DataFrame({k: ds[[d for d in GROUPS if GROUPS[d] == k]].mean(axis=1, skipna=False) for k in DATASET_GROUPS})
    g["score"] = g[list(DATASET_GROUPS)].mean(axis=1, skipna=False)
    for k in HARM_GROUPS:
        g[f"harmed_{k}"] = h[[d for d in GROUPS if GROUPS[d] == k]].sum(axis=1, min_count=1)
    return g


def missing_cells(points: pd.DataFrame) -> List[tuple]:
    """Cells of the registry without a result, apart from levels that do not exist for a dataset."""
    have = set(zip(points.config, points.dataset, points.split))
    return [(n, d, s) for n, c in configurations().items() for d in GROUPS for s in SPLITS
            if (c["mode"] == "none" or applicable(training_key(c), d)) and (n, d, s) not in have]


def freeze(points: pd.DataFrame, reference: str = "full", online: str = "A-online") -> Dict:
    """Rules 1 to 3 of D10 as made precise in D15. Returns the table and the chosen design."""
    g = scores(points)
    miss = missing_cells(points)
    if miss:
        return dict(complete=False, chosen=None, table=g, reason=f"{len(miss)} cells are missing; no decision")
    worst = np.exp(g[list(DATASET_GROUPS)].max(axis=1, skipna=False))
    g["rule2_gain"] = np.exp(g["score"]) <= GAIN
    g["rule2_no_loss"] = worst <= LOSS
    g["rule3_harm"] = [c != online or all(g.loc[c, f"harmed_{k}"] <= g.loc[reference, f"harmed_{k}"] for k in HARM_GROUPS)
                       for c in g.index]
    g["eligible"] = g.rule2_gain & g.rule2_no_loss & g.rule3_harm & g["score"].notna() & (g.index != reference)
    e = g[g.eligible]
    ch = e["score"].idxmin() if len(e) else reference
    why = ("no alternative meets the rules; the full model is kept" if ch == reference else
           f"{len(e)} alternative(s) meet the rules; the one with the best score replaces the full model")
    return dict(complete=True, chosen=ch, table=g, reason=why)
