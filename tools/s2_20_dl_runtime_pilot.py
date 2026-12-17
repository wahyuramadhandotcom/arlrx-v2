"""Runtime pilot of the deep-learning comparators on this computer (decision D9).

    .venv-dl\\Scripts\\python tools\\s2_20_dl_runtime_pilot.py [--models nhits,tide,lstm,chronos] [--steps 100]

Only time is measured. The series are synthetic, with the size of the real panels (number of
series, length, test length), so no real data are read and no accuracy is computed.
Chronos-3 weights (amazon/chronos-3-mini, Apache-2.0, about 93 MB) are downloaded from
Hugging Face on first use. Output: results/stage2/dl_runtime_<os>.csv (appended).
"""
from __future__ import annotations

import argparse
import csv
import logging
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "results" / "stage2" / f"dl_runtime_{platform.system().lower()}.csv"
SIZES = {"m5": (70, 1934, 291), "favorita": (1187, 1681, 252), "spr_like": (2000, 2192, 329)}
COV = ["promo"] + [f"d{k}" for k in range(6)]


def write(row):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)


def synthetic(U, T):
    rng = np.random.default_rng(0)
    d = pd.date_range("2013-01-01", periods=T)
    df = pd.DataFrame({"unique_id": np.repeat(np.arange(U), T), "ds": np.tile(d, U)})
    df["promo"] = rng.integers(0, 2, U * T).astype("float32")
    dow = np.tile(d.dayofweek.to_numpy(), U)
    for k in range(6):
        df[f"d{k}"] = (dow == k).astype("float32")
    df["y"] = (5 + 0.5 * np.sin(2 * np.pi * dow / 7) + 0.5 * df.promo + rng.normal(0, 0.3, U * T)).astype("float32")
    return df, d


def neural(name, size, steps):
    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import LSTM, NHITS, TiDE
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    U, T, H = SIZES[size]
    df, d = synthetic(U, T)
    kw = dict(h=1, input_size=56, loss=MSE(), futr_exog_list=COV, batch_size=32, windows_batch_size=1024, scaler_type="robust",
              inference_windows_batch_size=4096, random_seed=1, accelerator="cpu", logger=False, enable_checkpointing=False,
              enable_progress_bar=False, enable_model_summary=False)
    mk = {"nhits": lambda s: NHITS(max_steps=s, n_freq_downsample=[1, 1, 1], mlp_units=3 * [[256, 256]], **kw),
          "tide": lambda s: TiDE(max_steps=s, hidden_size=128, decoder_output_dim=8, temporal_decoder_dim=32, **kw),
          "lstm": lambda s: LSTM(max_steps=s, encoder_hidden_size=64, decoder_hidden_size=64, **kw)}[name]
    m = mk(steps)
    nf = NeuralForecast([m], freq="D")
    t0 = time.time()
    r = nf.cross_validation(df, n_windows=None, test_size=H, step_size=1, refit=False)
    total = time.time() - t0
    nf = NeuralForecast([mk(1)], freq="D")
    t0 = time.time()
    nf.cross_validation(df, n_windows=None, test_size=H, step_size=1, refit=False)
    one = time.time() - t0
    write(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), model=name, size=size, params=sum(p.numel() for p in m.parameters()),
               sec_per_100_steps=round((total - one) / max(steps - 1, 1) * 100, 2), overhead_and_rolling_forecast_s=round(one, 1),
               windows=len(r), windows_per_s="", threads=torch.get_num_threads()))


def chronos(n_windows=256):
    import torch
    from chronos import Chronos3Pipeline
    p = Chronos3Pipeline.from_pretrained("amazon/chronos-3-mini", device_map="cpu")
    rng = np.random.default_rng(0)
    for L in (256, 512):
        for nc in (0, 3):
            x = []
            for _ in range(n_windows):
                it = {"target": (rng.random(L) + 3).astype("float32")}
                if nc:
                    it["past_covariates"] = {f"c{i}": rng.random(L).astype("float32") for i in range(nc)}
                    it["future_covariates"] = {f"c{i}": rng.random(1).astype("float32") for i in range(nc)}
                x.append(it)
            t0 = time.time()
            # cross_learning must be off: with rolling origins a batch holds later windows of the same series
            p.predict_quantiles(x, prediction_length=1, quantile_levels=[0.5], batch_size=256, cross_learning=False)
            write(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), model="chronos-3-mini", size=f"context {L}, {nc} covariates",
                       params=sum(q.numel() for q in p.model.parameters()), sec_per_100_steps="", overhead_and_rolling_forecast_s="",
                       windows=n_windows, windows_per_s=round(n_windows / (time.time() - t0), 2), threads=torch.get_num_threads()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="tide,nhits,lstm,chronos")
    ap.add_argument("--sizes", default="m5,favorita,spr_like")
    ap.add_argument("--steps", type=int, default=100)
    a = ap.parse_args()
    for m in a.models.split(","):
        if m == "chronos":
            chronos()
        else:
            for s in a.sizes.split(","):
                neural(m, s, a.steps)
