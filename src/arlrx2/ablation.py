"""Registry of the Stage 3 configurations (decision D10). Data only; nothing is fitted here.

A configuration is the full model with one or more factors changed. Factors and levels:

  s1        adaptive (component B) | adaptive_nodiscount | adaptive_equal | adaptive_frozen |
            adaptive_noclosure | linear | structural | ets     (the last three: published AR-LRX)
  learner   lightgbm | xgboost
  features  v2 (closure-aware rich history) | v1 (published columns)
  mode      hybrid | aug | feature | direct | none             (arlrx2.stage2; none = stage one alone)
  gate      ewg | ewg_online | ewg_no_pool | scalar | panel | sa_main | ungated | -
  seeds     5 | 1

Every gate level reuses the same fitted corrections, so gate ablations cost no training.
"""
from __future__ import annotations

from typing import Dict, List

FULL = dict(s1="adaptive", learner="lightgbm", features="v2", mode="aug", gate="ewg", seeds=5)      # mode: D12


def _v(**kw) -> Dict:
    return {**FULL, **kw}


# 1. One factor at a time, from the full model
ONE_OUT: Dict[str, Dict] = {
    "full": _v(),
    "A-ungated": _v(gate="ungated"), "A-panel": _v(gate="panel"), "A-scalar": _v(gate="scalar"),
    "A-sa_main": _v(gate="sa_main"), "A-no_pool": _v(gate="ewg_no_pool"), "A-online": _v(gate="ewg_online"),
    "B-linear": _v(s1="linear"), "B-structural": _v(s1="structural"), "B-ets": _v(s1="ets"),
    "B-nodiscount": _v(s1="adaptive_nodiscount"), "B-equal": _v(s1="adaptive_equal"),
    "B-frozen": _v(s1="adaptive_frozen"), "B-noclosure": _v(s1="adaptive_noclosure"),
    "C-xgboost": _v(learner="xgboost"), "C-v1features": _v(features="v1"), "C-noS1feature": _v(mode="hybrid"), "C-oneseed": _v(seeds=1),
    "S-stage1only": _v(mode="none", gate="-"), "S-feature": _v(mode="feature", gate="-"), "S-direct": _v(mode="direct", gate="-"),
}

# 2. 2 x 2 x 2 factorial from the published model (0,0,0) to the full model (1,1,1):
#    A gate panel -> ewg; B stage one linear -> adaptive; C XGBoost on v1 features, residual model ->
#    LightGBM on v2 features with stage one as an extra feature
FACTORIAL: Dict[str, Dict] = {
    f"F{a}{b}{c}": dict(s1=("linear", "adaptive")[b], learner=("xgboost", "lightgbm")[c], features=("v1", "v2")[c],
                        mode=("hybrid", "aug")[c], gate=("panel", "ewg")[a], seeds=5)
    for a in (0, 1) for b in (0, 1) for c in (0, 1)}

# 3. Comparators. `same_inputs`: receives the v2 features, the closure rules and five seeds.
COMPARATORS: Dict[str, Dict] = {
    "AR-LRX (published)": dict(kind="hybrid", same_inputs=False), "AR-LRX, earlier pre-registered rule": dict(kind="hybrid", same_inputs=False),
    "LightGBM": dict(kind="tree", same_inputs=True), "XGBoost": dict(kind="tree", same_inputs=True),
    "LightGBM, refitted every 91 days": dict(kind="tree", same_inputs=True),
    "ETS": dict(kind="statistical", same_inputs=False), "Seasonal naive": dict(kind="statistical", same_inputs=False),
    "N-HiTS": dict(kind="deep", same_inputs=True), "TiDE": dict(kind="deep", same_inputs=True),
    "LSTM (SPR only)": dict(kind="deep", same_inputs=True), "Chronos-3-mini, zero-shot": dict(kind="foundation", same_inputs=False),
}


def training_key(c: Dict) -> tuple:
    """Configurations with the same key share their fitted second stage."""
    return (None,) if c["mode"] == "none" else tuple(
        c[k] for k in (("learner", "features", "mode", "seeds") if c["mode"] == "direct" else ("s1", "learner", "features", "mode", "seeds")))


def distinct_trainings() -> List[tuple]:
    return sorted({training_key(c) for c in [*ONE_OUT.values(), *FACTORIAL.values()]} - {(None,)}, key=str)


if __name__ == "__main__":
    n = len({tuple(sorted(c.items())) for c in [*ONE_OUT.values(), *FACTORIAL.values()]})
    print(f"{len(ONE_OUT)} one-out, {len(FACTORIAL)} factorial, {n} distinct configurations, "
          f"{len(distinct_trainings())} distinct second-stage trainings")
    for k in distinct_trainings():
        print("  ", k)
