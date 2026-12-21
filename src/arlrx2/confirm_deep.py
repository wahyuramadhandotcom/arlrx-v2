"""Deep-learning comparators of the confirmation (D25), primary split only.

The procedure is that of Stage 3 (`arlrx2.deep`, D17 as corrected in D18), unchanged:
N-HiTS, TiDE and Chronos-3-mini on DFF, IRPD and SPR. LSTM runs on SPR only (D9), as the
comparator of the published SPR study (Perin et al., 2025); it gets the same treatment as
N-HiTS and TiDE (inputs up to t - 1, known covariates and calendar, closed days masked, grid of
two input lengths x two sizes chosen on validation with seed 42, early stopping, refit with
five seeds, forecasts averaged) and, like N-HiTS, no per-window scaling: it has no layer
normalisation and the target is already on the log1p scale (D18).
The SPR pandemic origin has no deep comparators: it is a secondary analysis of component B.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from . import deep as D
from .splits import Cell

MODELS = {"dff": ("tide", "nhits", "chronos"), "irpd": ("tide", "nhits", "chronos"),
          "spr": ("tide", "nhits", "lstm", "chronos")}
DATASETS = tuple(MODELS)
LSTM_SIZES = (64, 128)
LSTM_LAYERS = 2
LSTM_SCALER = "identity"
SOURCES = D.SOURCES + ("confirmdata.py", "confirm.py", "confirm_deep.py")


def code_hash() -> str:
    here = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((here / f).read_bytes().replace(b"\r\n", b"\n") for f in SOURCES)).hexdigest()[:12]


def grid(model: str, freq: str) -> List[Dict]:
    if model != "lstm":
        return D.grid(model, freq)
    return [dict(input_size=i, size=s) for i in D.INPUT[freq] for s in LSTM_SIZES]


def make_model(model: str, cfg: Dict, covs: Sequence[str], seed: int, max_steps: int, early_stop: bool):
    if model != "lstm":
        return D.make_model(model, cfg, covs, seed, max_steps, early_stop)
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import LSTM
    s = cfg["size"]
    return LSTM(h=1, input_size=cfg["input_size"], encoder_hidden_size=s, encoder_n_layers=LSTM_LAYERS, decoder_hidden_size=s,
                loss=MSE(), valid_loss=MSE(), futr_exog_list=list(covs), max_steps=max_steps, val_check_steps=D.VAL_CHECK,
                early_stop_patience_steps=D.PATIENCE if early_stop else -1, batch_size=32, windows_batch_size=1024,
                inference_windows_batch_size=4096, scaler_type=LSTM_SCALER, random_seed=seed, accelerator="cpu", logger=False,
                enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)


def neural_select(cell: Cell, model: str, df: pd.DataFrame, covs, *, max_steps: int = D.MAX_STEPS, cfgs=None) -> Dict:
    """As `deep.neural_select`, for any model of MODELS."""
    D._quiet()
    p = cell.panel
    va = pd.DataFrame({"unique_id": cell.u[cell.va], "ds": cell.t[cell.va]})
    ok, y = cell.open[cell.va], cell.y[cell.va]
    out = []
    for cfg in cfgs or grid(model, p.freq):
        t0 = time.time()
        fc, steps = D.rolling(df, make_model(model, cfg, covs, D.SEEDS[0], max_steps, True), p.i_val, p.i_test, p.i_test - p.i_val)
        f = D.align(va, fc)
        out.append(dict(cfg=cfg, val_rmse=float(np.sqrt(np.mean((y[ok] - f[ok]) ** 2))), steps=steps, minutes=round((time.time() - t0) / 60, 2)))
    best = min(range(len(out)), key=lambda i: out[i]["val_rmse"])
    return dict(results=out, best=best)


def neural_final(cell: Cell, model: str, df: pd.DataFrame, covs, cfg: Dict, steps: int, seed: int) -> np.ndarray:
    """As `deep.neural_final`, for any model of MODELS."""
    D._quiet()
    p = cell.panel
    fc, _ = D.rolling(df, make_model(model, cfg, covs, seed, max(steps, 1), False), p.i_test, p.shape[0], 0)
    return D.align(D.test_index(cell)[["unique_id", "ds"]], fc)


__all__ = ["DATASETS", "MODELS", "code_hash", "grid", "make_model", "neural_final", "neural_select"]
