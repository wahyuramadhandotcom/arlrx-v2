"""Component A: the evidence-weighted gate (decision D4).

Forecast:  y_hat = S1 + w_i * c,  with one weight per series i, 0 <= w_i <= 1.

For series i the validation rows are grouped in calendar blocks b (7 days; 4 weeks for
weekly data). With r = y - S1 and c the second-stage correction,

    A_ib = sum r*c,   D_ib = sum c^2,   w_hat_i = sum_b A_ib / sum_b D_ib        (least squares)
    s2_i = K/(K-1) * sum_b (A_ib - w_hat_i D_ib)^2 / (sum_b D_ib)^2               (block variance)

Random-effects model over the panel:  w_hat_i ~ N(w_i, s2_i),  w_i ~ N(mu, tau2).
tau2 by Paule-Mandel, mu by precision weighting, both on w_hat truncated to TRUNC, because
the target lies in [0, 1] and a few near-empty corrections (D_i close to 0) would otherwise
dominate tau2. The pooled mean is itself discounted by its own evidence,
mu0 = mu * max(0, 1 - var(mu)/mu^2) and 0 if mu <= 0, so a panel without residual signal
falls back to the first stage. The weight of series i minimises

    J_i(w) = (SSE_i(w) - min SSE_i) / (D_i * s2_i)  +  (w - mu0)^2 / tau2

over a fine grid on [0, 1]; SSE_i(w) is the validation loss of the clipped forecast
max(S1 + w c, 0). Without clipping the first term equals (w - w_hat_i)^2 / s2_i, and J_i
is minimised by the usual precision-weighted mean.

Limits (checked in tools/s2_00_component_check.py):
    tau2 -> infinity      : the per-series scalar gate (validation argmin);
    tau2 = 0              : one common weight mu0 (a panel gate);
    no pooled evidence    : mu0 = 0, weights shrink to the first stage alone.

Why not "w* times the bootstrap share of R2u > 0" (the candidate in the working plan)?
R2u = 1 - sum (r-c)^2 / sum r^2 is the gain of the FULL correction, w = 1, and
R2u > 0  <=>  2 sum r*c > sum c^2  <=>  w_hat > 1/2. The share therefore measures evidence
for w > 1/2, not for w > 0, and penalises useful corrections that need a small weight.

Only validation data enter. `online_gate` re-estimates the weights in test time from the
outcomes observed before each block (ablation variant).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

GRID = np.round(np.linspace(0.0, 1.0, 101), 2)
TRUNC = (-1.0, 2.0)
MIN_BLOCKS = 4          # fewer blocks: the series has no own evidence and receives mu0
MIN_SERIES = 4          # fewer series: tau2 not identified, shrink towards 0 instead
S2_FLOOR = 1e-8


@dataclass
class GateResult:
    series: np.ndarray          # sorted series codes
    w: np.ndarray               # evidence-weighted gate
    w_ls: np.ndarray            # unrestricted least-squares weight
    se: np.ndarray              # block standard error of w_ls
    w_scalar: np.ndarray        # per-series validation argmin on the same grid
    w_panel: float              # validation argmin of the pooled loss
    mu: float = 0.0
    mu0: float = 0.0
    tau: float = 0.0
    info: Dict[str, float] = field(default_factory=dict)


def paule_mandel(x: np.ndarray, s2: np.ndarray, iters: int = 80):
    """Between-series variance, precision-weighted mean and the variance of that mean."""
    x, s2 = np.asarray(x, float), np.asarray(s2, float)

    def q(t):
        p = 1.0 / (s2 + t)
        m = np.sum(p * x) / np.sum(p)
        return np.sum(p * (x - m) ** 2) - (len(x) - 1)
    t = 0.0
    if len(x) > 1 and q(0.0) > 0:
        lo, hi = 0.0, 1.0
        while q(hi) > 0:
            hi *= 2.0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if q(mid) > 0 else (lo, mid)
        t = 0.5 * (lo + hi)
    p = 1.0 / (s2 + t)
    return float(t), float(np.sum(p * x) / np.sum(p)), float(1.0 / np.sum(p))


def block_stats(r, c, si, blk, n_series: int, n_blocks: int):
    k = si * n_blocks + blk
    f = lambda v: np.bincount(k, v, minlength=n_series * n_blocks).reshape(n_series, n_blocks)  # noqa: E731
    return f(r * c), f(c * c), f(np.ones_like(r))


def ls_weights(A, D, n):
    """Least-squares weight, its block variance and the number of blocks, per series."""
    K = (n > 0).sum(1)
    d = D.sum(1)
    ok = (d > 0) & (K >= MIN_BLOCKS)
    dd = np.where(d > 0, d, 1.0)
    w = np.where(d > 0, A.sum(1) / dd, 0.0)
    e2 = ((A - w[:, None] * D) ** 2).sum(1)
    s2 = np.where(ok, np.maximum(e2 * K / np.maximum(K - 1, 1) / dd ** 2, S2_FLOOR), np.inf)
    return w, s2, ok


def hyper(w, s2, ok, pool: bool = True, shrink_mean: bool = True):
    """(tau2, mu, mu0). Without pooling, or with too few series, the prior is centred at 0
    with tau2 = the positive part of w_hat^2 - s2 per series (James-Stein type)."""
    if not pool or ok.sum() < MIN_SERIES:
        return np.maximum(np.clip(w, *TRUNC) ** 2 - s2, 0.0), 0.0, 0.0
    t, mu, v = paule_mandel(np.clip(w[ok], *TRUNC), s2[ok])
    mu0 = (mu * max(0.0, 1.0 - v / mu ** 2) if mu > 0 else 0.0) if shrink_mean else mu
    return np.full(len(w), t), mu, float(np.clip(mu0, 0.0, 1.0))


def sse_curves(y, s1, c, si, n_series: int, grid=GRID, clip: bool = True) -> np.ndarray:
    out = np.empty((n_series, len(grid)))
    for j, g in enumerate(grid):
        p = s1 + g * c
        if clip:
            p = np.maximum(p, 0.0)
        out[:, j] = np.bincount(si, (y - p) ** 2, minlength=n_series)
    return out


def combine(sse, d, s2, ok, tau2, mu0, grid=GRID) -> np.ndarray:
    """argmin_w J_i(w) for every series (first grid value wins ties)."""
    own = np.zeros_like(sse)
    h = ok & np.isfinite(s2)
    own[h] = (sse[h] - sse[h].min(1, keepdims=True)) / (d[h] * s2[h])[:, None]
    prior = (grid[None, :] - mu0) ** 2 / np.maximum(tau2, 1e-12)[:, None]
    return grid[np.argmin(own + prior, axis=1)]


def evidence_gate(y, s1, c, series, day, *, block: int = 7, clip: bool = True, pool: bool = True,
                  shrink_mean: bool = True, grid=GRID) -> GateResult:
    """Weights from validation rows. `day` = integer period index; blocks are counted from the
    first validation period of the panel, so all series share the block boundaries."""
    y, s1, c = (np.asarray(v, float) for v in (y, s1, c))
    ids, si = np.unique(np.asarray(series), return_inverse=True)
    day = np.asarray(day, np.int64)
    blk = (day - day.min()) // block
    A, D, n = block_stats(y - s1, c, si, blk, len(ids), int(blk.max()) + 1)
    w, s2, ok = ls_weights(A, D, n)
    tau2, mu, mu0 = hyper(w, s2, ok, pool, shrink_mean)
    sse = sse_curves(y, s1, c, si, len(ids), grid, clip)
    we = combine(sse, D.sum(1), s2, ok, tau2, mu0, grid)
    return GateResult(series=ids, w=we, w_ls=w, se=np.sqrt(s2), w_scalar=grid[sse.argmin(1)],
                      w_panel=float(grid[sse.sum(0).argmin()]), mu=mu, mu0=mu0,
                      tau=float(np.sqrt(np.median(tau2))),
                      info={"n_series": len(ids), "n_without_evidence": int((~ok).sum()),
                            "n_blocks": int(blk.max()) + 1})


def online_gate(y, s1, c, series, day, test_start: int, *, block: int = 7, clip: bool = True) -> np.ndarray:
    """Row weights for all rows with day >= test_start, re-estimated at the start of every
    block from all rows with day < that block's start (validation rows and test rows whose
    outcome is already known). Returns NaN for validation rows."""
    y, s1, c = (np.asarray(v, float) for v in (y, s1, c))
    ids, si = np.unique(np.asarray(series), return_inverse=True)
    day = np.asarray(day, np.int64)
    # block boundaries are aligned with the test start
    b0 = (test_start - day.min() + block - 1) // block
    blk = (day - test_start) // block + b0
    nb, U = int(blk.max()) + 1, len(ids)
    A, D, n = block_stats(y - s1, c, si, blk, U, nb)
    S = np.empty((U, nb, len(GRID)), dtype=np.float32)
    k = si * nb + blk
    for j, g in enumerate(GRID):
        p = s1 + g * c
        if clip:
            p = np.maximum(p, 0.0)
        S[:, :, j] = np.bincount(k, (y - p) ** 2, minlength=U * nb).reshape(U, nb)
    C = np.cumsum(S, axis=1, dtype=np.float64)
    out = np.full(len(y), np.nan)
    for b in range(int(b0), nb):
        w, s2, ok = ls_weights(A[:, :b], D[:, :b], n[:, :b])
        tau2, _, mu0 = hyper(w, s2, ok)
        wb = combine(C[:, b - 1], D[:, :b].sum(1), s2, ok, tau2, mu0)
        m = blk == b
        out[m] = wb[si[m]]
    return out
