"""Stage 5: tree jobs of the confirmation (D25). Resumable.

    python tools/s5_10_confirm_run.py --plan                         list jobs and what is done
    python tools/s5_10_confirm_run.py [--dataset dff ...] [--max-hours 10]
    python tools/s5_10_confirm_run.py --source <folder> --quick      smoke test on dummy archives
    python tools/s5_10_confirm_run.py --check-ok                     are the code checks valid here?

Official results go to results/confirm/trees/ and are written only on Windows, from a
committed state of src/ and tools/ that contains the tag prereg-v2 (the guard of the data
refuses otherwise), after tools/s4_00_confirmdata_check.py and tools/s5_00_confirm_check.py
passed on this machine with the same code. Runs on dummy archives (--source) go to
results/_quick_confirm_* (git-ignored). No accuracy is printed. A stopped run continues with
the same command; at most the running job is lost. Jobs of another code version stop the run.

Exit codes: 0 all jobs done, 2 time limit reached (run again), 1 stopped or failed.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arlrx2 import confirm as C                                         # noqa: E402
from arlrx2 import guard                                                # noqa: E402
from arlrx2.ablation_fit import JobStore                                # noqa: E402
from arlrx2.paths import RESULTS, ROOT                                  # noqa: E402

QUICK_GRIDS = {"lightgbm": [dict(n_estimators=n, num_leaves=l, learning_rate=0.1) for n in (20, 40) for l in (7, 15)],
               "xgboost": [dict(n_estimators=n, max_depth=d, learning_rate=0.1) for n in (20, 40) for d in (3, 4)]}
QUICK_SEEDS = (42, 1)
CHECKS = ("confirmdata_check", "confirm_check")


def git(*a) -> str:
    r = subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "?"


def root_dir(source, out=None) -> Path:
    if out is not None:
        return Path(out).resolve()
    if platform.system() == "Windows" and source is None:
        return RESULTS / "confirm" / "trees"
    return RESULTS / f"_quick_confirm_{platform.system().lower()}"


def check_state() -> str:
    """Empty if both code checks passed on this machine with the code now in src/ and tools/."""
    osn = platform.system().lower()
    f = RESULTS / "confirm" / f"confirm_check_{osn}.json"
    g = RESULTS / "stage4" / f"confirmdata_check_{osn}.json"
    if not f.exists() or not g.exists():
        return "the code checks have not been run on this machine"
    o, p = json.loads(f.read_text(encoding="utf-8")), json.loads(g.read_text(encoding="utf-8"))
    if p.get("passed") != p.get("total"):
        return "tools/s4_00_confirmdata_check.py did not pass"
    if o.get("fit_code") != C.fit_code() or not o.get("all_ok"):
        return "tools/s5_00_confirm_check.py did not pass with the code now in src/"
    for x in (o, p):
        same = subprocess.run(["git", "--no-optional-locks", "diff", "--quiet", str(x.get("commit")), "HEAD", "--", "src", "tools"],
                              cwd=ROOT, capture_output=True)
        if same.returncode != 0:
            return "src/ or tools/ changed since the commit at which the checks were made"
    return ""


def log(root: Path, row: dict) -> None:
    f = root / "run_log.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def jobs(store: JobStore, datasets, code: str):
    todo, done, stale = [], 0, []
    for ds in datasets:
        for sp in C.splits_of(ds):
            for j in C.plan(ds, sp):
                m = store.meta(ds, sp, j)
                if m is None:
                    todo.append((ds, sp, j))
                elif m["code"] != code:
                    stale.append((ds, sp, j))
                else:
                    done += 1
    return todo, done, stale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="*", default=list(C.DATASETS), choices=C.DATASETS)
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--n-jobs", type=int, default=-1, help="threads of the tree learners")
    ap.add_argument("--source", type=Path, help="folder with archives to use instead of data/confirm/ (code tests)")
    ap.add_argument("--quick", action="store_true", help="tiny grid and two seeds (only with --source)")
    ap.add_argument("--out", type=Path, help="output folder of a run on dummy archives (only with --source)")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--check-ok", action="store_true")
    a = ap.parse_args()
    if a.check_ok:
        why = check_state()
        print("code checks valid" if not why else f"code checks needed: {why}")
        return int(bool(why))
    if (a.quick or a.out) and a.source is None:
        print("--quick and --out are only for dummy archives (--source)")
        return 1
    warnings.filterwarnings("ignore")
    datasets = [d for d in C.DATASETS if d in a.dataset]
    root, code, t0 = root_dir(a.source, a.out), C.fit_code(), time.time()
    store = JobStore(root)
    if a.source is None and not a.plan:
        unlocked, reason = guard.confirmation_status()
        if not unlocked:
            print(f"stopped: the data are locked ({reason})")
            return 1
    todo, done, stale = jobs(store, datasets, code)
    print(f"{done} jobs done, {len(todo)} to run, {len(stale)} from another code version; output {root}", flush=True)
    if a.plan:
        for ds in datasets:
            print(f"  {ds:13s} {sum(x[0] == ds for x in todo):4d} to run  ({len(C.splits_of(ds))} split(s))")
        return 0
    if stale:
        print("stopped: the code changed since these jobs were made; they are not mixed with new ones")
        return 1
    commit, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--untracked-files=all", "--", "src", "tools")
    official = root == (RESULTS / "confirm" / "trees").resolve() or root == RESULTS / "confirm" / "trees"
    if official:
        why = (f"src/ or tools/ is not committed:\n{dirty}" if dirty else "") or check_state()
        if why:
            print(f"stopped: {why}")
            return 1
    root.mkdir(parents=True, exist_ok=True)
    kw = dict(grids=QUICK_GRIDS, seeds=QUICK_SEEDS) if a.quick else {}
    d = cell = None
    for i, (ds, sp, j) in enumerate(todo):
        if (time.time() - t0) / 3600 >= a.max_hours:
            print(f"time limit reached, {len(todo) - i} jobs left; run the same command again to continue", flush=True)
            return 2
        row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), dataset=ds, split=sp, job=j, status="ok", runtime_min="",
                   commit=commit, dirty=bool(dirty), code=code)
        try:
            if d is None or d.name != ds:
                d = cell = None
                d = C.load(ds, a.source)
                if official:
                    info = root / "datasets" / f"{ds}.json"
                    info.parent.mkdir(parents=True, exist_ok=True)
                    info.write_text(json.dumps(d.info, indent=1, default=str), encoding="utf-8", newline="\n")
            if cell is None or cell.split != sp:
                cell = None
                cell = C.make_cell(d, sp)
            out = C.run_job(cell, j, cache=root / "cache_s1", n_jobs=a.n_jobs, ets_jobs=max(1, (os.cpu_count() or 1) - 1), **kw)
            store.save(out)
            row["runtime_min"] = out["meta"]["runtime_min"]
        except Exception:
            (root / "last_failure.txt").write_text(f"{ds} {sp} {j}\n{traceback.format_exc()}", encoding="utf-8")
            row["status"] = "failed"
            log(root, row)
            print(f"{ds} {sp} {j}: FAILED, see {root / 'last_failure.txt'}", flush=True)
            return 1
        log(root, row)
        print(f"[{i + 1}/{len(todo)}] {ds} {sp} {j}  {row['runtime_min']} min, total {(time.time() - t0) / 3600:.2f} h", flush=True)
    print("all tree jobs of this selection are done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
