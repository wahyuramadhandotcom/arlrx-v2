"""Deep-learning comparators on the development data (decisions D9, D14, D17).

N-HiTS and TiDE (neuralforecast) are trained; Chronos-3-mini is used zero-shot. They run on
the primary split only, after the design was frozen (D16), in the separate environment
`.venv-dl`. Nothing here imports torch until a model is fitted, so the data part is also
used by the checks and the analysis in the main environment.

Fairness and leakage rules (docs/stage2_design.md, section 6.2; made precise in D17):
  * one-step forecasts of exactly the test rows of the tree models, inputs up to t - 1;
  * target on the model scale of the panel (log1p; PharmaSales: units of the training SD);
  * the known covariates of the panel plus a calendar (day of week, day of month, month),
    known in advance for the forecast period;
  * closed days: masked out of the loss (`available_mask`), and in the input replaced by the
    last open value of the same weekday (weekly data: the last open value); days without a
    record inside a series are treated the same way; planned closures are forecast 0 in the
    evaluation, as for every model;
  * squared-error loss; grid of two input lengths x two sizes, chosen on the validation block
    with seed 42; early stopping on the last validation-length part of the training block;
    the chosen configuration is refitted on training + validation with five seeds for the
    number of steps at which its early-stopping loss was lowest (the check before training
    excluded), and the five forecasts are averaged;
  * per-window scaling: robust for TiDE, none for N-HiTS (D18).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .splits import Cell

SEEDS = (42, 1, 2, 3, 4)
MAX_STEPS = 3000
VAL_CHECK = 100
PATIENCE = 5                       # validation checks, i.e. 500 steps
INPUT = {"D": (28, 56), "W": (13, 26)}
SIZES = {"nhits": (128, 256), "tide": (64, 128)}
# D18: per-window robust scaling made N-HiTS diverge on windows with few open days (training loss
# above 10,000 on a synthetic panel with a six-month gap); the target is already on a stable scale
# (log1p or training SD), so N-HiTS gets no further scaling. TiDE, with layer normalisation, keeps it.
SCALER = {"nhits": "identity", "tide": "robust"}
CHRONOS = "amazon/chronos-3-mini"
CONTEXT = 256
MAX_WINDOWS, SAMPLE, SAMPLE_SEED = 50_000, 200, 20261217
CHUNK = 2_000                      # Chronos windows per stored piece (resumable)
SOURCES = ("panel.py", "splits.py", "devdata.py", "deep.py")


def code_hash() -> str:
    here = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((here / f).read_bytes().replace(b"\r\n", b"\n") for f in SOURCES)).hexdigest()[:12]


# ------------------------------------------------------------------------------------ data
def filled_target(cell: Cell) -> Tuple[np.ndarray, np.ndarray]:
    """(Y with closed or missing periods replaced, mask of usable periods), T x U.
    Periods before the first record of a series stay NaN (the series has not started)."""
    p = cell.panel
    Y = p.Y.copy()
    ok = np.isfinite(Y) & ~p.closed
    Z = np.where(ok, Y, np.nan)
    m = 7 if p.freq == "D" else 1
    out = Z.copy()
    for k in range(m):                              # last open value of the same weekday
        rows = np.arange(k, Z.shape[0], m)
        out[rows] = pd.DataFrame(Z[rows]).ffill().to_numpy()
    out = np.where(np.isnan(out), pd.DataFrame(Z).ffill().to_numpy(), out)   # no earlier same weekday yet
    started = np.cumsum(np.isfinite(Y), axis=0) > 0
    out = np.where(started, out, np.nan)
    return out, ok & started


def calendar(cell: Cell) -> pd.DataFrame:
    d = cell.panel.dates()
    cal = {"month_sin": np.sin(2 * np.pi * d.month / 12), "month_cos": np.cos(2 * np.pi * d.month / 12)}
    if cell.panel.freq == "D":
        for k in range(6):
            cal[f"dow{k}"] = (d.dayofweek == k).astype(float)
        cal["dom"] = d.day / 31.0
    return pd.DataFrame(cal)


def long_frame(cell: Cell, series: Optional[np.ndarray] = None) -> Tuple[pd.DataFrame, List[str]]:
    """neuralforecast frame with integer periods: unique_id, ds, y, available_mask, covariates."""
    p = cell.panel
    T, U = p.shape
    Yf, ok = filled_target(cell)
    cal = calendar(cell)
    covs = [f"cov_{c}" for c in p.cov_names] + list(cal.columns)
    uu = np.arange(U) if series is None else np.asarray(series)
    t, u = np.meshgrid(np.arange(T), uu, indexing="ij")
    t, u = t.ravel(), u.ravel()
    keep = np.isfinite(Yf[t, u])
    t, u = t[keep], u[keep]
    df = pd.DataFrame({"unique_id": u, "ds": t, "y": Yf[t, u].astype(np.float32), "available_mask": ok[t, u].astype(np.float32)})
    for j, c in enumerate(p.cov_names):
        df[f"cov_{c}"] = p.C[t, u, j].astype(np.float32)
    for c in cal.columns:
        df[c] = cal[c].to_numpy(np.float32)[t]
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    return df, covs


def test_index(cell: Cell, series: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Test rows of the cell (positions among the cell's test rows), optionally of some series."""
    t, u = cell.t[cell.te], cell.u[cell.te]
    pos = np.arange(len(t))
    if series is not None:
        m = np.isin(u, series)
        t, u, pos = t[m], u[m], pos[m]
    return pd.DataFrame({"unique_id": u, "ds": t, "pos": pos})


def chronos_sample(cell: Cell) -> Optional[np.ndarray]:
    """Series kept for Chronos: all, unless the test block has more than MAX_WINDOWS windows."""
    U = cell.panel.shape[1]
    if cell.te.sum() <= MAX_WINDOWS:
        return None
    return np.sort(np.random.default_rng(SAMPLE_SEED).choice(U, SAMPLE, replace=False))


# --------------------------------------------------------------------------- neural models
def _quiet():
    warnings.filterwarnings("ignore")
    for n in ("pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric", "neuralforecast"):
        logging.getLogger(n).setLevel(logging.ERROR)


def grid(model: str, freq: str) -> List[Dict]:
    return [dict(input_size=i, size=s) for i in INPUT[freq] for s in SIZES[model]]


def make_model(model: str, cfg: Dict, covs: Sequence[str], seed: int, max_steps: int, early_stop: bool):
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import NHITS, TiDE
    kw = dict(h=1, input_size=cfg["input_size"], loss=MSE(), valid_loss=MSE(), futr_exog_list=list(covs), max_steps=max_steps,
              val_check_steps=VAL_CHECK, early_stop_patience_steps=PATIENCE if early_stop else -1, batch_size=32,
              windows_batch_size=1024, inference_windows_batch_size=4096, scaler_type=SCALER[model], random_seed=seed,
              accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    s = cfg["size"]
    if model == "nhits":
        return NHITS(n_freq_downsample=[1, 1, 1], mlp_units=3 * [[s, s]], **kw)
    if model == "tide":
        return TiDE(hidden_size=s, decoder_output_dim=8, temporal_decoder_dim=32, **kw)
    raise ValueError(model)


def rolling(df: pd.DataFrame, model_obj, start: int, end: int, val_size: int) -> Tuple[pd.DataFrame, int]:
    """Train on periods < start (the last `val_size` of them for early stopping) and forecast
    every period start..end-1 one step ahead with the actual history. Returns (forecasts,
    training steps done)."""
    from neuralforecast import NeuralForecast
    nf = NeuralForecast([model_obj], freq=1)
    d = df[df.ds < end]
    r = nf.cross_validation(d, n_windows=None, test_size=end - start, step_size=1, val_size=val_size, refit=False,
                            id_col="unique_id", time_col="ds", target_col="y")
    col = [c for c in r.columns if c not in ("unique_id", "ds", "cutoff", "y")][0]
    m = nf.models[0]
    return r[["unique_id", "ds", col]].rename(columns={col: "f"}), best_step(m.valid_trajectories, m.train_trajectories)


def best_step(valid, train) -> int:
    """Step of the lowest early-stopping loss. The check at step 0 is made before any training
    and is never chosen (D18)."""
    v = [(int(s), float(l)) for s, l in valid if int(s) > 0]
    tr = [int(s) for s, _ in train]
    return min(v, key=lambda x: x[1])[0] if v else (max(tr) if tr else -1)


def align(rows: pd.DataFrame, fc: pd.DataFrame) -> np.ndarray:
    m = rows.merge(fc, on=["unique_id", "ds"], how="left")
    if m.f.isna().any():
        raise ValueError(f"{int(m.f.isna().sum())} rows without a forecast")
    return m.f.to_numpy(float)


def neural_select(cell: Cell, model: str, df: pd.DataFrame, covs, *, max_steps: int = MAX_STEPS, cfgs=None) -> Dict:
    """Each configuration with seed 42: training block, early stopping on its last part,
    one-step forecasts of the validation block; choice by validation RMSE on open rows."""
    _quiet()
    p = cell.panel
    va = pd.DataFrame({"unique_id": cell.u[cell.va], "ds": cell.t[cell.va]})
    ok = cell.open[cell.va]
    y = cell.y[cell.va]
    out = []
    for cfg in cfgs or grid(model, p.freq):
        t0 = time.time()
        fc, steps = rolling(df, make_model(model, cfg, covs, SEEDS[0], max_steps, True), p.i_val, p.i_test, p.i_test - p.i_val)
        f = align(va, fc)
        out.append(dict(cfg=cfg, val_rmse=float(np.sqrt(np.mean((y[ok] - f[ok]) ** 2))), steps=steps, minutes=round((time.time() - t0) / 60, 2)))
    best = min(range(len(out)), key=lambda i: out[i]["val_rmse"])
    return dict(results=out, best=best)


def neural_final(cell: Cell, model: str, df: pd.DataFrame, covs, cfg: Dict, steps: int, seed: int) -> np.ndarray:
    """Refit on training + validation with `steps` steps, one-step forecasts of the test rows."""
    _quiet()
    p = cell.panel
    fc, _ = rolling(df, make_model(model, cfg, covs, seed, max(steps, 1), False), p.i_test, p.shape[0], 0)
    return align(test_index(cell)[["unique_id", "ds"]], fc)


# ------------------------------------------------------------------------------------ Chronos
def chronos_inputs(cell: Cell, rows: pd.DataFrame, Yf: np.ndarray, context: int = CONTEXT) -> List[Dict]:
    """One input per test row: context of up to `context` periods before t, known covariates
    over the context and at t. Calendar dummies are left out: Chronos reads seasonality from
    the context, and every covariate costs as much as a series."""
    p = cell.panel
    out = []
    for u, t in zip(rows.unique_id.to_numpy(), rows.ds.to_numpy()):
        a = max(0, t - context)
        y = Yf[a:t, u]
        s = np.isfinite(y).argmax() if np.isfinite(y).any() else len(y)
        y = y[s:]
        it = {"target": y.astype(np.float32)}
        if p.cov_names:
            it["past_covariates"] = {c: p.C[a + s:t, u, j].astype(np.float32) for j, c in enumerate(p.cov_names)}
            it["future_covariates"] = {c: p.C[t:t + 1, u, j].astype(np.float32) for j, c in enumerate(p.cov_names)}
        out.append(it)
    return out


def chronos_predict(pipe, inputs: List[Dict], batch_size: int = 256) -> np.ndarray:
    """Mean forecast (squared-error loss), cross_learning off: a batch holds later windows of
    the same series, and sharing information within it would leak test outcomes (D9)."""
    _, mean = pipe.predict_quantiles(inputs, prediction_length=1, quantile_levels=[0.5], batch_size=batch_size,
                                     cross_learning=False)
    return np.array([float(np.asarray(m).ravel()[0]) for m in mean])


def load_chronos():
    from chronos import Chronos3Pipeline
    return Chronos3Pipeline.from_pretrained(CHRONOS, device_map="cpu")


# ------------------------------------------------------------------------------------ store
class DeepStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, dataset: str, name: str) -> Path:
        return self.root / "jobs" / dataset / f"{name}.npz"

    def has(self, dataset: str, name: str) -> bool:
        return self.path(dataset, name).exists()

    def save(self, dataset: str, name: str, meta: Dict, **arrays) -> None:
        f = self.path(dataset, name)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp.npz")
        meta = {**meta, "code": code_hash(), "platform": platform.platform(), "python": platform.python_version(),
                "threads": os.cpu_count()}
        np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
        os.replace(tmp, f)

    def load(self, dataset: str, name: str) -> Dict:
        with np.load(self.path(dataset, name)) as z:
            return {k: (json.loads(str(z[k])) if k == "meta" else z[k]) for k in z.files}
