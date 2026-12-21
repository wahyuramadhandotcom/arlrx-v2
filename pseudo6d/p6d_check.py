"""Code checks of step 6d (decision D27), before its run on the reference machine.

    python pseudo6d/p6d_check.py          writes results/pseudo6d/p6d_check_<os>.json
    python pseudo6d/p6d_check.py --reuse  the end-to-end check resumes earlier --quick steps (test
                                          machines that stop long processes; recorded as such)

Uses the development data (data/raw/) and, for the end-to-end check, the small caps and tiny
grid of --quick (output results/_quick_pseudo6d_<os>/, git-ignored). No accuracy is printed or
recorded. Checks:
  locked      the confirmation data stay locked in the process; the registered loader refuses;
              the audit hook stops any opening of a file under data/confirm/
  code        code hashes equal those of D25a/D26a; src/ and tools/ committed (also after the run)
  cut         the cut equals the first validation day of Stage 3; every pseudo dataset ends
              before it; every validation and test block of Stage 3 (all splits) starts after it
  format      the four datasets have the layout of the registered builders (frequency, base
              columns, covariates, caps, strata, origins, the moved dated origin); the module
              constant PANDEMIC is restored after the build
  rules       the name-dependent rules of the confirmation run: no ETS job on dff, B-noclosure
              own job where closures exist, 249 jobs in total
  determinism the same dataset built twice is identical
  end_to_end  `p6d_run.py all --quick`: every tree job, the analysis with nine decisions and
              the claims, the precision table whose full-set rows equal the analysis, the
              re-run test (exit 2 on an incomplete copy, exit 0 and REPRODUCED when complete)
  untouched   no file under data/confirm/ changed during the checks
"""
from __future__ import annotations

import os

os.environ["ARLRX2_FORCE_LOCK"] = "1"

import json                                                              # noqa: E402
import platform                                                          # noqa: E402
import subprocess                                                        # noqa: E402
import sys                                                               # noqa: E402
import time                                                              # noqa: E402
import traceback                                                         # noqa: E402
import warnings                                                          # noqa: E402
from pathlib import Path                                                 # noqa: E402

import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p6d_run as R                                                      # noqa: E402  (installs the audit hook)
from p6d_run import C, CE, PD                                             # noqa: E402
from arlrx2 import confirmdata as CD                                     # noqa: E402

RESULTS, CONFIRM = R.RESULTS, R.CONFIRM
RAWROOT = R.ROOT
OUT = RESULTS / "pseudo6d" / f"p6d_check_{platform.system().lower()}.json"
BASE = {"dff": ["Store", "Month", "Holiday", "DealShare", "PriceIndex", "Sales_lag1", "Sales_roll4"],
        "irpd": ["Store", "DayOfWeek", "DayOfMonth", "Month", "Holiday", "SNAP", "Sales_lag1", "Sales_roll7"],
        "spr": ["Store", "DayOfWeek", "DayOfMonth", "Month", "Holiday", "Promo_lag1", "Sales_lag1", "Sales_roll7"]}
BASE["spr_pandemic"] = BASE["spr"]


def snapshot() -> dict:
    return {str(p.relative_to(CONFIRM)): (p.stat().st_size, p.stat().st_mtime_ns) for p in CONFIRM.rglob("*") if p.is_file()} \
        if CONFIRM.exists() else {}


def check_locked():
    det = {}
    det["guard"] = R.guard.confirmation_status()
    assert det["guard"][0] is False
    try:
        CD.load("dff")
        raise AssertionError("CD.load did not refuse")
    except R.guard.ConfirmationLocked:
        det["loader_refuses"] = True
    f = CONFIRM / "README.md"
    try:
        open(f, "rb").close()
        raise AssertionError("the audit hook did not stop the opening")
    except PermissionError:
        det["audit_hook_stops_open"] = True
    return det


def check_code():
    c = R.codes()
    assert c == R.EXPECTED, c
    assert not R.git("status", "--porcelain", "--untracked-files=all", "--", "src", "tools")
    return dict(codes=c)


def check_cut(data):
    det = {}
    for src in PD.CUT:
        s3 = PD.stage3_cut(src)
        assert s3 == PD.CUT[src], (src, s3)
        firsts = []
        for sp in ("primary", "roll0", "roll1", "roll2", "roll3"):
            f = RESULTS / "stage3" / "ablation" / "jobs" / src / sp / "none__lightgbm__v2__direct.npz"
            with np.load(f) as z:
                firsts.append(json.loads(str(z["meta"]))["dates"]["validation"][0])
        assert min(firsts) >= PD.CUT[src], (src, firsts)
        det[src] = dict(cut=PD.CUT[src], earliest_stage3_validation_start=min(firsts))
    for name, d in data.items():
        src = "m5" if name in ("dff", "irpd") else "favorita"
        dates = d.panel.dates()
        end = dates[-1] + pd.Timedelta(days=6 if d.panel.freq == "W" else 0)
        assert end < pd.Timestamp(PD.CUT[src]), (name, end)
        det[name] = dict(last_day=str(end.date()))
    return det


def check_format(data):
    det = {}
    exp_freq = {"dff": "W", "irpd": "D", "spr": "D", "spr_pandemic": "D"}
    for name, d in data.items():
        i = d.info
        assert i["name"] == name and i["freq"] == exp_freq[name] == d.panel.freq
        assert i["base"] == BASE[name] == d.base_names, (name, i["base"])
        assert i["pseudo"]["note"] == PD.NOTE
        cap = PD.QUICK_CAP[name.split("_")[0]]
        for s, c in i["selection"]["counts"].items():
            assert c["selected"] <= c["qualified"] <= c["candidates"]
            assert cap is None or c["selected"] == min(cap, c["qualified"])
        det[name] = dict(series=int(d.panel.shape[1]), periods=int(d.panel.shape[0]), split=i["split"], counts=i["selection"]["counts"])
    assert len(data["spr"].info["selection"]["counts"]) == 2
    assert data["spr"].info["pseudo"]["stores"] == data["spr_pandemic"].info["pseudo"]["stores"]
    pdates = PD.pandemic_dates()
    sp = data["spr_pandemic"].info["split"]
    assert sp["validation"][0] == pdates["val_start"] == "2013-12-18" and sp["test"][0] == pdates["test_start"] == "2014-03-11", sp
    assert sp["test"][1] == "2014-04-21", sp
    assert CD.PANDEMIC["val_start"] == "2019-12-18" and CD.PANDEMIC["test_start"] == "2020-03-11"
    assert data["spr_pandemic"].info["origins"] is None and tuple(data["dff"].info["origins"]) == (13, 26)
    det["spr_pandemic_dates"] = pdates
    return det


def check_rules():
    n = {ds: sum(len(C.plan(ds, sp)) for sp in C.splits_of(ds)) for ds in C.DATASETS}
    assert not any(j.startswith("ets__") for sp in C.splits_of("dff") for j in C.plan("dff", sp))
    for ds in ("irpd", "spr"):
        assert any(j.startswith("adaptive_noclosure__") for j in C.plan(ds, "primary"))
    assert sum(n.values()) == 249, n
    return dict(jobs=n)


def check_determinism():
    a, b = PD.build("irpd", None, quick=True), PD.build("irpd", None, quick=True)
    for x, y in ((a.panel.Y, b.panel.Y), (a.panel.C, b.panel.C), (a.base, b.base), (a.rows[0], b.rows[0]), (a.rows[1], b.rows[1])):
        assert np.array_equal(x, y, equal_nan=True)
    assert a.info["series"] == b.info["series"]
    return dict(series=len(a.info["series"]))


def check_end_to_end(reuse: bool):
    root = R.root_of(True)
    old = [p for p in root.iterdir() if p.name not in ("cache_data", "_old")] if root.exists() else []
    if old and not reuse:                                                             # start from scratch, keep the data cache
        keep = root / "_old" / time.strftime("%Y%m%d_%H%M%S")
        keep.mkdir(parents=True)
        for p in old:
            p.rename(keep / p.name)
    t = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", str(HERE / "p6d_run.py"), "all", "--quick"], cwd=R.ROOT,
                       capture_output=True, text=True)
    (root / "check_end_to_end.log").parent.mkdir(parents=True, exist_ok=True)
    (root / "check_end_to_end.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    assert r.returncode == 0, f"exit {r.returncode}; see {root / 'check_end_to_end.log'}"
    dec = json.loads((root / "analysis" / "decision.json").read_text(encoding="utf-8"))
    assert dec["complete"] and len(dec["decisions"]) == 9 and set(dec["claims"]) == set(CE.HYPOTHESES)
    assert dec["fit_code"] == R.EXPECTED["fit"] and dec["eval_code"] == R.EXPECTED["eval"] and not dec["official"]
    jobs = len(list((root / "trees" / "jobs").glob("*/*/*.npz")))
    assert jobs == 249, jobs
    steps = json.loads((root / "rerun_test" / "steps.json").read_text(encoding="utf-8"))
    assert steps["incomplete"]["ok"] and steps["complete"]["ok"], steps
    prec = (root / "precision" / "precision.md").read_text(encoding="utf-8")
    assert "Full-set rows against" in prec
    return dict(minutes=round((time.time() - t) / 60, 1), tree_jobs=jobs, rerun_incomplete_exit=steps["incomplete"]["exit_code"],
                rerun_complete_exit=steps["complete"]["exit_code"], reproduced=steps["complete"]["comparison"]["reproduced"],
                worst_tree_rel_diff_pct=steps["complete"]["comparison"]["worst_tree_rel_diff_pct"])


def main() -> int:
    warnings.filterwarnings("ignore")
    reuse = "--reuse" in sys.argv          # test machines that stop long processes: steps were run before, resumed here
    before = snapshot()
    res, data = {}, {}

    def run(name, fn, *a):
        t = time.time()
        try:
            res[name] = dict(ok=True, detail=fn(*a))
        except Exception as e:                                          # noqa: BLE001
            res[name] = dict(ok=False, detail=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        res[name]["seconds"] = round(time.time() - t, 1)
        print(f"{name:12s} {'ok' if res[name]['ok'] else 'FAILED'}  ({res[name]['seconds']} s)", flush=True)

    run("locked", check_locked)
    run("code", check_code)
    cache = R.root_of(True) / "cache_data"
    for name in C.DATASETS:
        try:
            data[name] = PD.load(name, cache, quick=True)
        except Exception:                                               # noqa: BLE001
            print(traceback.format_exc())
    run("cut", check_cut, data)
    run("format", check_format, data)
    run("rules", check_rules)
    run("determinism", check_determinism)
    run("end_to_end", check_end_to_end, reuse)
    run("code_after", check_code)
    def untouched():
        assert snapshot() == before, "a file under data/confirm/ changed"
        return dict(files=len(before))

    run("untouched", untouched)
    ok = sum(v["ok"] for v in res.values())
    rec = dict(all_ok=ok == len(res), passed=ok, total=len(res), checks=res, end_to_end_resumed_from_earlier_steps=reuse, commit=R.git("rev-parse", "--short", "HEAD"),
               pseudo6d_committed=not R.git("status", "--porcelain", "--untracked-files=all", "--", "pseudo6d"),
               codes=R.codes(), platform=platform.platform(), python=platform.python_version(),
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8", newline="\n")
    print(f"\n{ok} of {len(res)} checks passed; record {OUT}")
    return 0 if rec["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
