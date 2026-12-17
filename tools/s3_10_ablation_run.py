"""Stage 3 ablation: fit every second-stage training of the registry (D10, D12, D15). Resumable.

    python tools/s3_10_ablation_run.py --plan                       list jobs and what is done
    python tools/s3_10_ablation_run.py [--dataset m5 ...] [--split primary ...] [--max-hours 10]
    python tools/s3_10_ablation_run.py --quick                      smoke test, few series, tiny grid

Official results go to results/stage3/ablation/ and are written only on Windows (the reference
machine) from a committed state of src/ and tools/, after tools/s3_00_ablation_check.py has passed
on this machine with the same fitting code. Any other run goes to results/_quick_*
(git-ignored). No accuracy is printed. A stopped run continues with the same command; at most
the running job is lost. Jobs made by a different version of the fitting code stop the run
(--redo-stale fits them again), so results of two code versions are never mixed.

Files: jobs/<dataset>/<split>/<job>.npz and cache_s1/ (git-ignored), run_log.csv (tracked).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arlrx2 import devdata                                                # noqa: E402
from arlrx2.ablation_fit import JobStore, code_hash, plan, run_job        # noqa: E402
from arlrx2.paths import RESULTS, ROOT                                    # noqa: E402
from arlrx2.splits import SPLITS, make_cell, subset_series                # noqa: E402

ORDER = ("pharma_weekly", "pharma_daily", "m5", "rossmann", "favorita")
QUICK_STORES = {"m5": 2, "favorita": 1, "rossmann": 60}
QUICK_GRIDS = {"lightgbm": [dict(n_estimators=n, num_leaves=l, learning_rate=0.1) for n in (20, 40) for l in (7, 15)],
               "xgboost": [dict(n_estimators=n, max_depth=d, learning_rate=0.1) for n in (20, 40) for d in (3, 4)]}
QUICK_SEEDS = (42, 1)


def git(*a) -> str:
    r = subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "?"


def root_dir(quick: bool) -> Path:
    if platform.system() == "Windows" and not quick:
        return RESULTS / "stage3" / "ablation"
    return RESULTS / f"_quick_stage3_{platform.system().lower()}{'_tiny' if quick else ''}"


def check_state(code: str) -> str:
    """Empty if the code checks passed here, on all datasets, for this version of the fitting code."""
    f = RESULTS / "stage3" / f"ablation_check_{platform.system().lower()}.json"
    if not f.exists():
        return f"{f.name} does not exist"
    o = json.loads(f.read_text(encoding="utf-8"))
    if o["fit_code"] != code:
        return "the checks were made with another version of the fitting code"
    if not o["all_ok"]:
        return "a check failed: " + "; ".join(k for k, v in o["checks"].items() if not v["ok"])
    lost = [d for d in ORDER if not any(k.startswith(f"{d}:") for k in o["checks"])]
    return f"no data checks for {lost}" if lost else ""


def load_dataset(name: str, quick: bool):
    d = devdata.load(name)
    if quick and name in QUICK_STORES:
        d = subset_series(d, np.flatnonzero(d.panel.store < QUICK_STORES[name]))
    return d


def log(root: Path, row: dict) -> None:
    f = root / "run_log.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="*", default=list(ORDER), choices=ORDER)
    ap.add_argument("--split", nargs="*", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--n-jobs", type=int, default=-1, help="threads of the tree learners")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--redo-stale", action="store_true")
    ap.add_argument("--check-ok", action="store_true", help="only report whether the code checks are valid (exit code 0 or 1)")
    a = ap.parse_args()
    if a.check_ok:
        why = check_state(code_hash())
        print("code checks valid" if not why else f"code checks needed: {why}")
        return int(bool(why))
    warnings.filterwarnings("ignore")
    root, code, t0 = root_dir(a.quick), code_hash(), time.time()
    store = JobStore(root)
    todo, done, stale = [], 0, []
    for ds in [d for d in ORDER if d in a.dataset]:
        for sp in [s for s in SPLITS if s in a.split]:
            for j in plan(ds, sp):
                m = store.meta(ds, sp, j)
                if m is None:
                    todo.append((ds, sp, j))
                elif m["code"] != code:
                    stale.append((ds, sp, j))
                else:
                    done += 1
    print(f"{done} jobs done, {len(todo)} to run, {len(stale)} from another code version; output {root.relative_to(ROOT)}", flush=True)
    if a.plan:
        for ds in ORDER:
            print(f"  {ds:14s} {sum(x[0] == ds for x in todo):4d} to run")
        return 0
    if stale and not a.redo_stale:
        print("stopped: the fitting code changed since these jobs were made; --redo-stale fits them again")
        return 1
    commit, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--untracked-files=all", "--", "src", "tools")
    if root.parent.name == "stage3" and dirty:
        print("stopped: src/ or tools/ is not committed. Commit first, so that every official number has a commit.\n" + dirty)
        return 1
    if root.parent.name == "stage3" and check_state(code):
        print(f"stopped: {check_state(code)}. Run tools/s3_00_ablation_check.py --data {' '.join(ORDER)} first")
        return 1
    root.mkdir(parents=True, exist_ok=True)
    todo = sorted(todo + stale, key=lambda x: (ORDER.index(x[0]), SPLITS.index(x[1])))
    kw = dict(grids=QUICK_GRIDS, seeds=QUICK_SEEDS) if a.quick else {}
    d = cell = None
    for i, (ds, sp, j) in enumerate(todo):
        if (time.time() - t0) / 3600 >= a.max_hours:
            print(f"time limit reached, {len(todo) - i} jobs left; run the same command again to continue", flush=True)
            return 0
        row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), dataset=ds, split=sp, job=j, status="ok", runtime_min="", commit=commit,
                   dirty=bool(dirty), code=code)
        try:
            if d is None or d.name != ds:
                d = cell = None
                d = load_dataset(ds, a.quick)
            if cell is None or cell.split != sp:
                cell = None
                cell = make_cell(d, sp)
            out = run_job(cell, j, cache=root / "cache_s1", n_jobs=a.n_jobs, ets_jobs=max(1, (os.cpu_count() or 1) - 1), **kw)
            store.save(out)
            row["runtime_min"] = out["meta"]["runtime_min"]
        except Exception:
            (root / "last_failure.txt").write_text(f"{ds} {sp} {j}\n{traceback.format_exc()}", encoding="utf-8")
            row["status"] = "failed"
            log(root, row)
            print(f"{ds} {sp} {j}: FAILED, see {root / 'last_failure.txt'}", flush=True)
            raise
        log(root, row)
        print(f"[{i + 1}/{len(todo)}] {ds} {sp} {j}  {row['runtime_min']} min, total {(time.time() - t0) / 3600:.2f} h", flush=True)
    print("all jobs of this selection are done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
