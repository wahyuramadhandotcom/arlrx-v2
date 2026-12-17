"""Stage 3 fitting: first stages and second-stage trainings of the ablation (D10, D12, D15).

One *job* is one second-stage training at one cell (dataset x split). It stores what every
configuration that shares the training needs, nothing about accuracy:

    val    seeds x validation rows    model estimated on the training block
    test   seeds x test rows          model estimated on training + validation
    params, val_rmse of each grid configuration, first-stage name, row counts, code hash

Steps of a job (validation and test outcomes never enter an earlier step):
  1. choice among the four grid configurations: fit on training rows, lowest validation RMSE
     of the target, seed 42, as `stage2.select`;
  2. modes with a gate: the chosen configuration refitted on the training rows with the other
     seeds; the gate is later estimated from the mean of these validation corrections;
  3. refit on training + validation with every seed; test rows predicted once.
Configurations that differ only in the number of trees share one fit: the first n trees of a
longer model are the shorter model (checked exactly in tools/s3_00_ablation_check.py).

Rows: closed days and rows without a first-stage forecast never train a model. A missing
first-stage forecast on an evaluated row is replaced by the last open value and counted.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .ablation import FACTORIAL, ONE_OUT, training_key
from .panel import history
from .published import NotApplicable, published_stage1, v1_features
from .splits import DETECT, Cell
from .stage1 import adaptive_stage1
from .stage2 import GRID_LGBM, GRID_XGB, SEEDS, feature_matrix, make_learner, targets

ADAPTIVE = {"adaptive": {}, "adaptive_equal": dict(combine="equal"), "adaptive_nodiscount": dict(half_lives=(np.inf,)),
            "adaptive_frozen": "frozen", "adaptive_noclosure": dict(closure_aware=False)}
GRIDS = {"lightgbm": GRID_LGBM, "xgboost": GRID_XGB}
GATED = ("hybrid", "aug")
REFIT = {"D": 91, "W": 13}
FIT_SOURCES = ("panel.py", "stage1.py", "stage2.py", "devdata.py", "splits.py", "published.py", "ablation_fit.py")
EXTRA = {"XGBoost": ("xgboost", "v2", "direct", 5)}            # comparator trainings besides the registry


def code_hash(files: Sequence[str] = FIT_SOURCES) -> str:
    """Hash of the code that produces a stored job (line endings ignored)."""
    here = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((here / f).read_bytes().replace(b"\r\n", b"\n") for f in files)).hexdigest()[:12]


# --------------------------------------------------------------------------- job plan
def resolve(key: tuple, dataset: str) -> tuple:
    """Training key -> stored job. The one-seed row reads the first seed of the five-seed job;
    without closed days in the data `adaptive_noclosure` is the full first stage."""
    key = tuple(key[:-1]) + (len(SEEDS),)
    if key[0] == "adaptive_noclosure" and dataset not in DETECT:
        key = ("adaptive",) + key[1:]
    return key


def job_name(key: tuple) -> str:
    k = key[:-1]
    return "__".join(k if len(k) == 4 else ("none",) + k)


def applicable(key: tuple, dataset: str) -> bool:
    return not (key[0] == "ets" and dataset == "rossmann")


def plan(dataset: str, split: str) -> List[str]:
    """Names of the jobs of one cell, full model first."""
    keys = [training_key(c) for c in [*ONE_OUT.values(), *FACTORIAL.values()]] + list(EXTRA.values())
    out = []
    for k in keys:
        if k == (None,) or not applicable(k, dataset):
            continue
        n = job_name(resolve(k, dataset))
        if n not in out:
            out.append(n)
    if split == "primary":                                  # origins: the test block is shorter than 91 days
        out.append("none__lightgbm__v2__refit91")
    return out


# ------------------------------------------------------------------------ first stages
def _digest(*parts) -> str:
    h = hashlib.sha256()
    for a in parts:
        h.update(np.ascontiguousarray(a).tobytes() if isinstance(a, np.ndarray) else repr(a).encode())
    return h.hexdigest()[:16]


def _save(f: Path, a) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp.npy")
    np.save(tmp, a)
    os.replace(tmp, f)


def stage1_rows(cell: Cell, kind: str, cache: Optional[Path] = None, n_jobs: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """(p1, p2) of `published.py`, NaN where there is no forecast."""
    if ("s1", kind) in cell.memo:
        return cell.memo["s1", kind]
    code = code_hash(("panel.py", "stage1.py", "devdata.py", "splits.py", "published.py"))
    if kind in ADAPTIVE:
        kw = ADAPTIVE[kind]
        p = cell.panel if kw == "frozen" else cell.full     # forecasts for t never use t or later
        kw = dict(freeze_after=p.i_test) if kw == "frozen" else kw
        mask = p.closed if kw.get("closure_aware", True) else np.zeros(1)
        f = cache and cache / f"{cell.name}_{kind}_{_digest(code, platform.system(), p.Y, p.C, mask, kw)}.npy"
        if f and f.exists():
            pred = np.load(f)
        else:
            pred = adaptive_stage1(p, **kw).pred
            if f:
                _save(f, pred)
        v = pred[cell.t, cell.u]
        out = (v, v)
    else:
        f = cache and cache / (f"{cell.name}_{cell.split}_{kind}_"
                               f"{_digest(code, platform.system(), cell.y, cell.base, cell.t, cell.u, cell.panel.i_val, cell.panel.i_test)}.npy")
        if f and f.exists():
            a = np.load(f)
        else:
            a = np.stack(published_stage1(cell, kind, n_jobs))
            if f:
                _save(f, a)
        out = (a[0], a[1])
    cell.memo["s1", kind] = out
    return out


def last_open(cell: Cell) -> np.ndarray:
    if "last" not in cell.memo:
        cell.memo["last"] = np.nan_to_num(history(cell.panel)["last"][cell.t, cell.u])
    return cell.memo["last"]


def filled(cell: Cell, v: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(v), v, last_open(cell))


def features(cell: Cell, which: str) -> np.ndarray:
    if ("X", which) not in cell.memo:
        for k in [k for k in cell.memo if k[0] == "X"]:      # one matrix in memory at a time
            del cell.memo[k]
        cell.memo["X", which] = v1_features(cell) if which == "v1" else feature_matrix(cell.panel, cell.rows, cell.base)
    return cell.memo["X", which]


# ----------------------------------------------------------------------- second stage
def predict_n(model, X, n: int) -> np.ndarray:
    if type(model).__module__.startswith("lightgbm"):
        return model.predict(X, num_iteration=n)
    return model.predict(X, iteration_range=(0, n))


def choose(learner: str, grid, X_tr, g_tr, X_va, g_va, ok_va, seed: int, n_jobs: int):
    """(configuration, validation RMSE per grid entry, validation forecasts of the choice)."""
    rmse = np.full(len(grid), np.inf)
    groups: Dict[str, List[int]] = {}
    for i, g in enumerate(grid):
        groups.setdefault(json.dumps({k: v for k, v in g.items() if k != "n_estimators"}, sort_keys=True), []).append(i)
    preds = {}
    for idx in groups.values():
        n_max = max(grid[i]["n_estimators"] for i in idx)
        m = make_learner(learner, {**grid[idx[0]], "n_estimators": n_max}, seed, n_jobs).fit(X_tr, g_tr)
        for i in idx:
            preds[i] = predict_n(m, X_va, grid[i]["n_estimators"])
            rmse[i] = float(np.sqrt(np.mean((g_va[ok_va] - preds[i][ok_va]) ** 2)))
    best = int(np.argmin(rmse))                              # first configuration wins ties
    return grid[best], rmse, preds[best]


def run_job(cell: Cell, name: str, *, cache: Optional[Path] = None, n_jobs: int = -1, seeds: Sequence[int] = SEEDS,
            grids: Optional[Dict] = None, ets_jobs: int = 1) -> Dict:
    t0 = time.time()
    s1_kind, learner, feats, mode = name.split("__")
    refit = mode == "refit91"
    mode = "direct" if refit else mode
    kind = "adaptive" if s1_kind == "none" else s1_kind       # direct models use the rows of the full model
    grid = (grids or GRIDS)[learner]
    p1, p2 = stage1_rows(cell, kind, cache, ets_jobs)
    tr, va, te, y = cell.tr, cell.va, cell.te, cell.y
    X = features(cell, feats)
    ok1, ok2 = cell.open & np.isfinite(p1), cell.open & np.isfinite(p2)

    Xm, tg, off1 = targets(mode, X, y, filled(cell, p1))
    a = tr & ok1
    params, rmse, first = choose(learner, grid, Xm[a], tg[a], Xm[va], tg[va], ok1[va], seeds[0], n_jobs)
    V = [first]
    if mode in GATED:
        V += [make_learner(learner, params, s, n_jobs).fit(Xm[a], tg[a]).predict(Xm[va]) for s in seeds[1:]]
    del Xm

    Xm, tg, _ = targets(mode, X, y, filled(cell, p2))
    if not refit:
        b = (tr | va) & ok2
        W = [make_learner(learner, params, s, n_jobs).fit(Xm[b], tg[b]).predict(Xm[te]) for s in seeds]
    else:
        W = np.empty((len(seeds), int(te.sum())))
        seg = (cell.t - cell.panel.i_test) // REFIT[cell.panel.freq]
        for k in range(int(seg[te].max()) + 1):
            b, q = ok2 & (cell.t < cell.panel.i_test + k * REFIT[cell.panel.freq]), te & (seg == k)
            for i, s in enumerate(seeds):
                W[i, q[te]] = make_learner(learner, params, s, n_jobs).fit(Xm[b], tg[b]).predict(Xm[q])
    meta = dict(job=name, dataset=cell.name, split=cell.split, mode=mode, seeds=list(map(int, seeds)), params=params,
                grid=list(grid), val_rmse=[round(float(r), 8) for r in rmse], n_features=int(Xm.shape[1]), n_fit_rows=int(a.sum()),
                n_val_rows=int(va.sum()), n_test_rows=int(te.sum()), n_s1_missing_val=int((va & ~np.isfinite(p1)).sum()),
                n_s1_missing_test=int((te & ~np.isfinite(p2)).sum()), dates=cell.describe(), code=code_hash(),
                platform=platform.platform(), python=platform.python_version(), runtime_min=round((time.time() - t0) / 60, 3))
    return dict(val=np.asarray(V, np.float32), test=np.asarray(W, np.float32), meta=meta)


# -------------------------------------------------------------------------- job store
class JobStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, dataset: str, split: str, name: str) -> Path:
        return self.root / "jobs" / dataset / split / f"{name}.npz"

    def save(self, out: Dict) -> Path:
        m = out["meta"]
        f = self.path(m["dataset"], m["split"], m["job"])
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp.npz")
        np.savez(tmp, val=out["val"], test=out["test"], meta=np.array(json.dumps(m)))
        os.replace(tmp, f)
        return f

    def meta(self, dataset: str, split: str, name: str) -> Optional[Dict]:
        f = self.path(dataset, split, name)
        if not f.exists():
            return None
        with np.load(f) as z:
            return json.loads(str(z["meta"]))

    def load(self, dataset: str, split: str, name: str) -> Dict:
        with np.load(self.path(dataset, split, name)) as z:
            return dict(val=z["val"], test=z["test"], meta=json.loads(str(z["meta"])))


__all__ = ["ADAPTIVE", "NotApplicable", "JobStore", "applicable", "code_hash", "job_name", "plan", "resolve", "run_job", "stage1_rows"]
