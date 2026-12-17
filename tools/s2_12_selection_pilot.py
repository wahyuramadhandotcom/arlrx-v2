"""Stage 2 pilot behind decisions D4 and D5, on the stored runs of the earlier study.

    python tools/s2_12_selection_pilot.py

(1) Identity check: for every series x first-stage unit of M5 and Favorita, R2u > 0 if and only
    if the least-squares weight is above 1/2; number of units switched off by the earlier
    main rule with a useful small weight (0 < w_hat <= 1/2).
(2) Choosing the first stage per series on validation: panel RMSE of the hybrid (with the
    evidence-weighted gate) chosen per series, against always using the linear first stage.
Nothing is fitted. Output: results/stage2/selection_pilot_<os>.csv
"""
from __future__ import annotations

import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arlrx2 import devdata                                         # noqa: E402
from arlrx2.gate import evidence_gate                              # noqa: E402
from arlrx2.paths import RESULTS                                   # noqa: E402

STAGES = ("linear", "structural", "struct_linear", "ets")


def main():
    rows = []
    for ds in ("m5", "favorita"):
        J = devdata.earlier_repo() / "results" / "stage3" / "confirm" / "jobs" / ds / "primary"
        n = off = small = exceptions = 0
        val, test, key = [], [], None
        for c in STAGES:
            o = pd.read_pickle(J / f"{c}.pkl")
            t, d = o["trace"], o["decisions"].set_index("series")
            r, k = t["y_val"] - t["s1_val"], t["corrections_val"][t["g_best"]]
            ids, si = np.unique(t["series_val"], return_inverse=True)
            w = np.bincount(si, r * k) / np.bincount(si, k * k)
            r2u = 1 - np.bincount(si, (r - k) ** 2) / np.bincount(si, r * r)
            exceptions += int(((r2u > 0) != (w > 0.5)).sum())
            m = d["sa_main_w"].reindex(ids).to_numpy() == 0
            n, off, small = n + len(ids), off + int(m.sum()), small + int((m & (w > 0) & (w <= 0.5)).sum())
            g = evidence_gate(t["y_val"], t["s1_val"], k, t["series_val"], t["days_val"])
            ov, ot = np.lexsort((t["days_val"], t["series_val"])), np.lexsort((t["days_test"], t["series_test"]))
            pv = np.maximum(t["s1_val"] + g.w[si] * k, 0)
            st = np.searchsorted(ids, t["series_test"])
            pt = np.maximum(t["s1_test"] + g.w[st] * t["correction_test"], 0)
            val.append(np.bincount(si, (t["y_val"] - pv) ** 2) / np.bincount(si))
            test.append(pt[ot])
            cur = (t["series_test"][ot], t["days_test"][ot], np.expm1(t["y_test"][ot]))
            if key is not None and not (np.array_equal(cur[0], key[0]) and np.array_equal(cur[1], key[1])):
                raise ValueError("test rows differ between first stages")
            key = cur
        pick = np.argmin(np.stack(val, 1), axis=1)
        s = np.searchsorted(ids, key[0])
        P = np.stack(test, 1)
        rm = lambda p: float(np.sqrt(np.mean((key[2] - np.expm1(p)) ** 2)))  # noqa: E731
        lin, sel = rm(P[:, 0]), rm(P[np.arange(len(s)), pick[s]])
        rows.append(dict(dataset=ds, units=n, identity_exceptions=exceptions, units_off_main_rule=off, off_with_weight_0_to_half=small,
                         rmse_always_linear=round(lin, 3), rmse_selected=round(sel, 3), selected_vs_linear_pct=round((sel / lin - 1) * 100, 2),
                         **{f"chosen_{c}": int((pick == i).sum()) for i, c in enumerate(STAGES)}))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "stage2" / f"selection_pilot_{platform.system().lower()}.csv", index=False)


if __name__ == "__main__":
    main()
