"""Component C: second-stage learners and the comparators that share their inputs (decision D6).

`feature_matrix` gives the second stage and every tree comparator the same rows and the
same columns, so a difference between them is a difference of model structure:

    hybrid   target y - S1, features X            forecast S1 + w c
    aug      target y - S1, features X and S1      forecast S1 + w c    <- full model (D12)
    feature  target y,      features X and S1      forecast f(X, S1)   (S1 only as a feature)
    direct   target y,      features X             forecast f(X)       (no first stage)

Closed days are never used for fitting. Each learner is fitted with SEEDS and averaged.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from .panel import Panel, extra_history, history

SEEDS = (42, 1, 2, 3, 4)
GRID_LGBM = tuple(dict(n_estimators=n, num_leaves=l, learning_rate=0.05) for n in (300, 900) for l in (31, 127))
GRID_XGB = tuple(dict(n_estimators=n, max_depth=d, learning_rate=0.05) for n in (300, 900) for d in (6, 9))
MODES = ("hybrid", "aug", "feature", "direct")


def make_learner(kind: str, params: Dict, seed: int, n_jobs: int = -1):
    if kind == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(**params, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                 n_jobs=n_jobs, verbose=-1)
    if kind == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(**params, subsample=0.8, colsample_bytree=0.8, max_bin=256, tree_method="hist",
                                random_state=seed, n_jobs=n_jobs)
    raise ValueError(kind)


def feature_matrix(panel: Panel, rows: Tuple[np.ndarray, np.ndarray], base: np.ndarray, *, h: int = 1,
                   rich: bool = True) -> np.ndarray:
    """`base` = the dataset's own columns (n x q); adds closure-aware history features."""
    t, u = rows
    cols = [np.asarray(base, np.float32)]
    if rich:
        for d in (history(panel, h), extra_history(panel, h)):
            cols += [v[t, u].astype(np.float32)[:, None] for v in d.values()]
    return np.concatenate(cols, axis=1)


def targets(mode: str, X, y, s1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(features, target, offset) of a mode; forecast = offset + f(features)."""
    if mode not in MODES:
        raise ValueError(mode)
    if mode in ("aug", "feature"):
        X = np.concatenate([X, np.asarray(s1, np.float32)[:, None]], axis=1)
    off = np.zeros(len(y)) if mode in ("feature", "direct") else np.asarray(s1, float)
    return X, y - off, off


def fit_predict(kind: str, params: Dict, X_fit, y_fit, X_eval, seeds: Sequence[int] = SEEDS, n_jobs: int = -1) -> np.ndarray:
    return np.mean([make_learner(kind, params, s, n_jobs).fit(X_fit, y_fit).predict(X_eval) for s in seeds], axis=0)


def select(kind: str, grid: Sequence[Dict], X_tr, y_tr, X_va, y_va, *, n_jobs: int = -1, seed: int = SEEDS[0]):
    """Configuration with the lowest validation RMSE of the target (first wins ties)."""
    best = (np.inf, None)
    for params in grid:
        p = make_learner(kind, params, seed, n_jobs).fit(X_tr, y_tr).predict(X_va)
        r = float(np.sqrt(np.mean((y_va - p) ** 2)))
        if r < best[0]:
            best = (r, params)
    return best[1], best[0]
