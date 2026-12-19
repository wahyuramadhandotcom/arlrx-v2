"""Full model against the deep-learning comparators, primary split (D9, D16, D17).

    .venv\\Scripts\\python.exe tools\\s3_40_dl_analyse.py [--quick]

Main environment. Reads the frozen full model and LightGBM with the same inputs from the
ablation jobs (results/stage3/ablation) and the deep-learning forecasts from
results/stage3/deep. Every comparison uses the rows both forecasts cover (Chronos: the 200
sampled series on Favorita and Rossmann) and the outcome rules of the ablation (clipping at 0,
planned closures 0, original scale), with the two-way bootstrap of `ablation_eval`.

Outputs in results/stage3/deep/: comparators.csv, selection.csv, report.md.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arlrx2 import ablation_eval as E                                      # noqa: E402
from arlrx2 import deep as D                                               # noqa: E402
from arlrx2.ablation_fit import JobStore, filled, stage1_rows              # noqa: E402
from s3_10_ablation_run import root_dir as ablation_root                   # noqa: E402
from s3_30_dl_run import ORDER, chronos_parts, load, root_dir as deep_root  # noqa: E402

FULL, LGBM = "adaptive__lightgbm__v2__aug", "none__lightgbm__v2__direct"
NAMES = {"tide": "TiDE", "nhits": "N-HiTS", "chronos": "Chronos-3-mini, zero-shot"}


def full_model(cell, store, cache):
    """Test forecasts of the frozen full model (aug second stage, evidence-weighted gate)."""
    z = store.load(cell.name, "primary", FULL)
    p1, p2 = stage1_rows(cell, "adaptive", cache)
    g = E.gate_weights(cell, p1, p2, z["val"].mean(0, dtype=float), z["test"].mean(0, dtype=float), ["ewg"])["ewg"]
    return filled(cell, p2)[cell.te] + g["rows"] * z["test"].mean(0, dtype=float)


def deep_lines(cell, ds: D.DeepStore):
    """(name, positions among the test rows, forecasts) of the finished deep models."""
    n = int(cell.te.sum())
    for m in ("tide", "nhits"):
        fs = [ds.path(cell.name, f"{m}_seed{s}") for s in D.SEEDS]
        if all(f.exists() for f in fs):
            yield NAMES[m], np.arange(n), np.mean([ds.load(cell.name, f"{m}_seed{s}")["forecast"] for s in D.SEEDS], axis=0, dtype=float)
    rows, k = chronos_parts(cell)
    if k and all(ds.has(cell.name, f"chronos_part{i}") for i in range(k)):
        z = [ds.load(cell.name, f"chronos_part{i}") for i in range(k)]
        yield NAMES["chronos"], np.concatenate([a["pos"] for a in z]), np.concatenate([a["forecast"] for a in z]).astype(float)


def compare(cell, full, pos, pred, name, lgbm):
    m = np.zeros(int(cell.te.sum()), bool)
    m[pos] = True
    p = np.zeros(len(m))
    p[pos] = pred
    N = E.counts(cell, m)
    h = N.sum(1) > 0                               # series covered; the bootstrap draws among these only
    N = N[h]
    wu, wb = E.draws(*N.shape)
    out = []
    for ref, f in (("full model", full), ("LightGBM, same inputs", lgbm)):
        Ef, Ec = E.sse_cells(cell, f, m)[h], E.sse_cells(cell, p, m)[h]
        a, b = E.replicate(Ef, N, wu, wb), E.replicate(Ec, N, wu, wb)
        l = np.log(E.series_rmse(Ef, N) / E.series_rmse(Ec, N))
        lim = lambda x: (E.pct(np.percentile(x, 2.5)), E.pct(np.percentile(x, 97.5)))  # noqa: E731
        out.append(dict(dataset=cell.name, comparator=name, reference=ref, rows_covered=float(m.mean()), n_series=int(len(N)),
                        comparator_panel_rmse=float(np.sqrt(Ec.sum() / N.sum())), reference_panel_rmse=float(np.sqrt(Ef.sum() / N.sum())),
                        ref_vs_it_panel_pct=E.pct(np.log(np.sqrt(Ef.sum() / Ec.sum()))), panel_lo=lim(a[0] - b[0])[0], panel_hi=lim(a[0] - b[0])[1],
                        ref_vs_it_geo_pct=E.pct(l.mean()), geo_lo=lim(a[1] - b[1])[0], geo_hi=lim(a[1] - b[1])[1], n_ref_better=int((l < 0).sum())))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    ar, dr = ablation_root(a.quick), deep_root(a.quick)
    store, ds = JobStore(ar), D.DeepStore(dr)
    rows, sel = [], []
    for name in ORDER:
        if not (dr / "jobs" / name).exists():
            continue
        cell = load(name, a.quick)
        lines = list(deep_lines(cell, ds))
        for m in ("tide", "nhits"):
            if ds.has(name, f"{m}_select"):
                s = ds.load(name, f"{m}_select")["meta"]
                sel += [dict(dataset=name, model=NAMES[m], chosen=r["cfg"] == s["best"], **r["cfg"], val_rmse=r["val_rmse"], steps=r["steps"],
                             minutes=r["minutes"]) for r in s["results"]]
        if not lines:
            continue
        full = full_model(cell, store, ar / "cache_s1")
        lgbm = store.load(name, "primary", LGBM)["test"].mean(0, dtype=float)
        for n, pos, f in lines:
            rows += compare(cell, full, pos, f, n, lgbm)
        print(f"{name}: {len(lines)} comparators", flush=True)
    if not rows:
        print("nothing to analyse yet")
        return 1
    df, sl = pd.DataFrame(rows), pd.DataFrame(sel)
    df.round(6).to_csv(dr / "comparators.csv", index=False, lineterminator="\n")
    sl.round(6).to_csv(dr / "selection.csv", index=False, lineterminator="\n")
    L = ["# Deep-learning comparators, primary split of the development data", "",
         "Exploratory (D9, D16, D17). `ref_vs_it` < 0: the reference (full model, or LightGBM with the same inputs) is more "
         "accurate than the comparator. Generated by `tools/s3_40_dl_analyse.py`; do not edit.", "",
         df.drop(columns=["comparator_panel_rmse", "reference_panel_rmse"]).to_markdown(index=False, floatfmt=".2f"), "",
         "## Configuration choice (validation block, seed 42)", "", sl.to_markdown(index=False, floatfmt=".4f")]
    (dr / "report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(f"report: {dr / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
