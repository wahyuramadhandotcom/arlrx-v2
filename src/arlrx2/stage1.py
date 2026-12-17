"""Component B: the adaptive first stage (decision D5).

One discounted ridge regression per series and half-life H,

    beta_t = argmin_b  sum_{j <= t-h} lam^(t-h-j) (y_j - x_j'b)^2 + kappa |b|^2 ,  lam = 2^(-1/H),

with x = intercept, day of week, the covariates known in advance, day of week x the
structural key (Promo in Rossmann, SNAP in M5, holiday in Favorita) and the closure-aware
history features of `arlrx2.panel.history`. It nests the earlier first stages: H = infinity
is the recursive per-series linear model with the structural store x day-of-week x promo
effects; a short half-life lets level and effects follow a shift.

The half-lives are not selected; their forecasts are combined with weights learnt online
from each series' own past one-step errors,

    w_H,t  proportional to  exp( -n_t/2 * (MSE_H,t / min_H' MSE_H',t - 1) ),

where MSE_H,t is discounted with half-life EVIDENCE_HALF_LIFE and n_t is the discounted
number of 7-day blocks behind it. Equal weights are used until WARMUP errors are known.

Every forecast for period t uses outcomes up to t - h only, in the training, validation
and test blocks alike. Training residuals for the second stage are therefore genuine
out-of-sample errors and no cross-fitting is needed.

Ablation switches: `half_lives=(inf,)` (no discounting), `combine="equal"`, `freeze_after`
(coefficients and weights fixed after that period), `closure_aware=False`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .panel import Panel, history

HALF_LIVES = {"D": (np.inf, 364.0, 182.0, 91.0, 56.0), "W": (np.inf, 52.0, 26.0, 13.0, 8.0)}
EVIDENCE_HALF_LIFE = {"D": 182.0, "W": 26.0}
BURN_IN = {"D": 56, "W": 26}
WARMUP = {"D": 28, "W": 8}
BLOCK = {"D": 7, "W": 1}
KAPPA = 1.0


@dataclass
class Stage1Result:
    pred: np.ndarray        # T x U, combined forecast (NaN during burn-in), not clipped
    members: np.ndarray     # T x U x K
    weights: np.ndarray     # T x U x K
    half_lives: tuple


def design(panel: Panel, h: int = 1, closure_aware: bool = True, harmonics: int = 0) -> np.ndarray:
    T, U = panel.shape
    cols = [np.ones((T, U, 1))]
    if panel.freq == "D":
        dow = panel.dates().dayofweek.to_numpy()
        D = np.zeros((T, U, 7))                     # all seven days: the ridge penalty is then
        for k in range(7):                          # symmetric and no baseline day has to be chosen
            D[dow == k, :, k] = 1.0
        cols.append(D)
        if panel.interact is not None:
            cols.append(D * panel.C[:, :, [panel.interact]])
    cols.append(panel.C)
    if harmonics:
        doy = panel.dates().dayofyear.to_numpy()
        F = np.stack([f(2 * np.pi * k * doy / 365.25) for k in range(1, harmonics + 1) for f in (np.sin, np.cos)], 1)
        cols.append(np.repeat(F[:, None, :], U, axis=1))
    cols += [v[..., None] for v in history(panel, h, closure_aware).values()]
    return np.concatenate(cols, axis=2)


def discounted_ridge(Y, X, half_life: float, skip, *, h: int = 1, kappa: float = KAPPA, burn_in: int = 56,
                     freeze_after: Optional[int] = None) -> np.ndarray:
    """h-step forecasts of all series. `skip` marks periods that must not update the model."""
    T, U, p = X.shape
    lam = 1.0 if np.isinf(half_life) else 0.5 ** (1.0 / half_life)
    K = np.eye(p) * kappa
    K[0, 0] = 1e-6                                  # intercept practically unpenalised
    S, b = np.zeros((U, p, p)), np.zeros((U, p))
    n = np.zeros(U, int)
    beta = np.zeros((U, p))
    out = np.full((T, U), np.nan)
    good = np.isfinite(Y) & ~skip & np.isfinite(X).all(2)
    for t in range(T):
        j = t - h                                   # newest outcome known when t is forecast
        if j >= 0 and (freeze_after is None or j < freeze_after):
            ok = good[j]
            if ok.any():
                x, y = X[j][ok], Y[j][ok]
                S[ok] = lam * S[ok] + x[:, :, None] * x[:, None, :]
                b[ok] = lam * b[ok] + x * y[:, None]
                n[ok] += 1
            if (n >= burn_in).any():
                beta = np.linalg.solve(S + K, b[..., None])[..., 0]
        xt = X[t]
        usable = (n >= burn_in) & np.isfinite(xt).all(1)
        out[t] = np.where(usable, (np.nan_to_num(xt) * beta).sum(1), np.nan)
    return out


def online_weights(members, Y, skip, *, h: int = 1, half_life: float = 182.0, block: int = 7, warmup: int = 28,
                   freeze_after: Optional[int] = None) -> np.ndarray:
    T, U, K = members.shape
    g = 0.5 ** (1.0 / half_life)
    A, n, seen = np.zeros((U, K)), np.zeros(U), np.zeros(U, int)
    W = np.empty((T, U, K))
    ok_all = np.isfinite(Y) & ~skip & np.isfinite(members).all(2)
    for t in range(T):
        j = t - h
        if j >= 0 and (freeze_after is None or j < freeze_after):
            ok = ok_all[j]
            A[ok] = g * A[ok] + (Y[j][ok][:, None] - members[j][ok]) ** 2
            n[ok] = g * n[ok] + 1.0
            seen[ok] += 1
        mse = A / np.maximum(n, 1e-12)[:, None]
        rel = mse / np.maximum(mse.min(1, keepdims=True), 1e-12) - 1.0
        w = np.exp(-0.5 * (n / block)[:, None] * rel)
        w[seen < warmup] = 1.0
        W[t] = w / w.sum(1, keepdims=True)
    return W


def adaptive_stage1(panel: Panel, *, h: int = 1, half_lives: Optional[Sequence[float]] = None, combine: str = "online",
                    closure_aware: bool = True, harmonics: int = 0, kappa: float = KAPPA,
                    freeze_after: Optional[int] = None, evidence_half_life: Optional[float] = None) -> Stage1Result:
    f = panel.freq
    hl = tuple(HALF_LIVES[f] if half_lives is None else half_lives)
    X = design(panel, h, closure_aware, harmonics)
    skip = panel.closed if closure_aware else np.zeros_like(panel.closed)
    M = np.stack([discounted_ridge(panel.Y, X, H, skip, h=h, kappa=kappa, burn_in=BURN_IN[f],
                                   freeze_after=freeze_after) for H in hl], axis=2)
    if combine == "online":
        W = online_weights(M, panel.Y, skip, h=h, block=BLOCK[f], warmup=WARMUP[f], freeze_after=freeze_after,
                           half_life=EVIDENCE_HALF_LIFE[f] if evidence_half_life is None else evidence_half_life)
    elif combine == "equal":
        W = np.full(M.shape, 1.0 / len(hl))
    else:
        raise ValueError(combine)
    return Stage1Result(pred=(M * W).sum(2), members=M, weights=W, half_lives=hl)
