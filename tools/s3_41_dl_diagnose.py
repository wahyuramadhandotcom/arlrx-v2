"""Validation against test RMSE of the deep-learning comparators (decision D19).

    .venv\\Scripts\\python.exe tools\\s3_41_dl_diagnose.py [--dataset ...]

Written after the test comparison had shown TiDE about twice as inaccurate as the full model
on Rossmann, to tell a failed fit from a weak model: if a comparator is already weak on the
validation block, before any test row is used, the test result reflects the model and the
fixed procedure of D17, not a fault. Model scale, open rows. Output:
results/stage3/deep/diagnosis_val_test.csv (rows of a dataset are replaced by a new run).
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
from arlrx2 import deep as D                                    # noqa: E402
from arlrx2.ablation_fit import JobStore                        # noqa: E402
from arlrx2.paths import RESULTS                                # noqa: E402
from s3_30_dl_run import ORDER, load                            # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="*", default=list(ORDER), choices=ORDER)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    root = RESULTS / "stage3"
    ds, js = D.DeepStore(root / "deep"), JobStore(root / "ablation")
    sel = pd.read_csv(root / "deep" / "selection.csv")
    rows = []
    for name in a.dataset:
        c = load(name, False)
        y, ok = c.y[c.te], c.open[c.te]
        r = lambda f: float(np.sqrt(np.mean((y[ok] - f[ok]) ** 2)))  # noqa: E731
        lj = js.load(name, "primary", "none__lightgbm__v2__direct")
        lv = min(lj["meta"]["val_rmse"])
        rows.append(dict(dataset=name, model="LightGBM, same inputs", val_rmse=lv, test_rmse=r(lj["test"].mean(0, dtype=float)),
                         test_rmse_first_seed=r(lj["test"][0].astype(float)), val_ratio_to_lightgbm=1.0))
        for m, nm in (("tide", "TiDE"), ("nhits", "N-HiTS")):
            F = [ds.load(name, f"{m}_seed{s}")["forecast"].astype(float) for s in D.SEEDS]
            v = float(sel[(sel.dataset == name) & (sel.model == nm) & sel.chosen].val_rmse.iloc[0])
            rows.append(dict(dataset=name, model=nm, val_rmse=v, test_rmse=r(np.mean(F, 0)), test_rmse_first_seed=r(F[0]),
                             val_ratio_to_lightgbm=v / lv))
        print(name, "done", flush=True)
    f = root / "deep" / "diagnosis_val_test.csv"
    df = pd.DataFrame(rows)
    if f.exists():
        old = pd.read_csv(f)
        df = pd.concat([old[~old.dataset.isin(df.dataset)], df], ignore_index=True)
    df.round(5).to_csv(f, index=False, lineterminator="\n")
    print(df.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
