"""Deep-learning comparators on the primary split of the development data (D9, D14, D16, D17).

Runs in the deep-learning environment:
    .venv-dl\\Scripts\\python.exe tools\\s3_30_dl_run.py [--dataset ...] [--models tide nhits chronos] [--max-hours 10]
    .venv-dl\\Scripts\\python.exe tools\\s3_30_dl_run.py --plan
    .venv-dl\\Scripts\\python.exe tools\\s3_30_dl_run.py --quick        smoke test, few series, 30 steps

Official results go to results/stage3/deep/ and are written only on Windows, from a committed
state of src/ and tools/, after the design was frozen (results/stage3/ablation/freeze.json) and
after tools/s3_31_dl_check.py passed here with the same code. Any other run goes to
results/_quick_* (git-ignored). Resumable: a stopped run loses at most the running job.
No accuracy on test rows is printed; the validation RMSE of the configuration choice is.

Jobs per dataset: <model>_select (four configurations, seed 42), <model>_seed<s> (refit with
five seeds), chronos_part<k> (pieces of 2,000 test windows).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arlrx2 import deep as D                                       # noqa: E402
from arlrx2 import devdata                                         # noqa: E402
from arlrx2.paths import RESULTS, ROOT                             # noqa: E402
from arlrx2.splits import make_cell, subset_series                 # noqa: E402
from s3_10_ablation_run import QUICK_STORES                         # noqa: E402

ORDER = ("pharma_weekly", "pharma_daily", "m5", "rossmann", "favorita")
MODELS = ("tide", "nhits", "chronos")


def git(*a) -> str:
    r = subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "?"


def root_dir(quick: bool) -> Path:
    if platform.system() == "Windows" and not quick:
        return RESULTS / "stage3" / "deep"
    return RESULTS / f"_quick_deep_{platform.system().lower()}{'_tiny' if quick else ''}"


def preconditions(code: str) -> str:
    f = RESULTS / "stage3" / "ablation" / "freeze.json"
    if not f.exists() or not json.loads(f.read_text(encoding="utf-8"))["complete"]:
        return "the design is not frozen yet (results/stage3/ablation/freeze.json)"
    c = RESULTS / "stage3" / f"dl_check_{platform.system().lower()}.json"
    if not c.exists():
        return f"{c.name} does not exist: run tools/s3_31_dl_check.py first"
    o = json.loads(c.read_text(encoding="utf-8"))
    if o["code"] != code or not o["all_ok"]:
        return "the deep-learning checks failed or were made with other code: run tools/s3_31_dl_check.py again"
    return ""


def load(name: str, quick: bool):
    """The primary cell; in smoke tests the same series as the ablation smoke test."""
    d = devdata.load(name)
    if quick and name in QUICK_STORES:
        d = subset_series(d, np.flatnonzero(d.panel.store < QUICK_STORES[name]))
    return make_cell(d, "primary")


def jobs(dataset: str, models) -> list:
    out = []
    for m in models:
        out += [f"{m}_select"] + [f"{m}_seed{s}" for s in D.SEEDS] if m != "chronos" else ["chronos"]
    return out


def chronos_parts(cell):
    rows = D.test_index(cell, D.chronos_sample(cell))
    return rows, int(np.ceil(len(rows) / D.CHUNK))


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
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=MODELS)
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    root, code, t0 = root_dir(a.quick), D.code_hash(), time.time()
    store = D.DeepStore(root)
    commit, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--untracked-files=all", "--", "src", "tools")
    official = root.parent.name == "stage3"
    if official:
        why = preconditions(code) or (f"src/ or tools/ is not committed:\n{dirty}" if dirty else "")
        if why and not a.plan:
            print(f"stopped: {why}")
            return 1
    todo = [(ds, j) for ds in ORDER if ds in a.dataset for j in jobs(ds, [m for m in MODELS if m in a.models])
            if not (j != "chronos" and store.has(ds, j))]
    print(f"{len(todo)} jobs open (Chronos counted once per dataset); output {root.relative_to(ROOT)}", flush=True)
    if a.plan:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    steps = 30 if a.quick else D.MAX_STEPS
    cell = frame = None
    for ds, j in todo:
        if (time.time() - t0) / 3600 >= a.max_hours:
            print("time limit reached; run the same command again to continue", flush=True)
            return 0
        if cell is None or cell.name != ds:
            cell = frame = None
            cell = load(ds, a.quick)
        base = dict(dataset=ds, commit=commit, dirty=bool(dirty), code=code)
        try:
            if j == "chronos":
                rows, n = chronos_parts(cell)
                pipe = None
                Yf = D.filled_target(cell)[0]
                for k in range(n):
                    name = f"chronos_part{k}"
                    if store.has(ds, name):
                        continue
                    if (time.time() - t0) / 3600 >= a.max_hours:
                        print("time limit reached; run the same command again to continue", flush=True)
                        return 0
                    pipe = pipe or D.load_chronos()
                    t1 = time.time()
                    r = rows.iloc[k * D.CHUNK:(k + 1) * D.CHUNK]
                    f = D.chronos_predict(pipe, D.chronos_inputs(cell, r, Yf))
                    meta = dict(job=name, part=k, parts=n, sampled=D.chronos_sample(cell) is not None, n_rows=len(r),
                                minutes=round((time.time() - t1) / 60, 3))
                    store.save(ds, name, meta, pos=r.pos.to_numpy(), forecast=f.astype(np.float32))
                    log(root, dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), job=name, status="ok", runtime_min=meta["minutes"], **base))
                    print(f"{ds} {name} of {n}: {meta['minutes']} min, total {(time.time() - t0) / 3600:.2f} h", flush=True)
                continue
            if frame is None:
                frame = D.long_frame(cell)
            df, covs = frame
            model = j.split("_")[0]
            t1 = time.time()
            if j.endswith("_select"):
                s = D.neural_select(cell, model, df, covs, max_steps=steps)
                b = s["results"][s["best"]]
                meta = dict(job=j, model=model, results=s["results"], best=b["cfg"], best_steps=b["steps"], covariates=covs,
                            minutes=round((time.time() - t1) / 60, 3))
                store.save(ds, j, meta)
                print(f"{ds} {j}: " + "; ".join(f"{r['cfg']} val RMSE {r['val_rmse']:.4f}, {r['steps']} steps" for r in s["results"]), flush=True)
            else:
                sel = store.load(ds, f"{model}_select")["meta"]
                seed = int(j.split("seed")[1])
                f = D.neural_final(cell, model, df, covs, sel["best"], sel["best_steps"], seed)
                meta = dict(job=j, model=model, seed=seed, cfg=sel["best"], steps=sel["best_steps"], minutes=round((time.time() - t1) / 60, 3))
                store.save(ds, j, meta, forecast=f.astype(np.float32))
            log(root, dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), job=j, status="ok", runtime_min=meta["minutes"], **base))
            print(f"{ds} {j}: {meta['minutes']} min, total {(time.time() - t0) / 3600:.2f} h", flush=True)
        except Exception:
            (root / "last_failure.txt").write_text(f"{ds} {j}\n{traceback.format_exc()}", encoding="utf-8")
            log(root, dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), job=j, status="failed", runtime_min="", **base))
            print(f"{ds} {j}: FAILED, see {root / 'last_failure.txt'}", flush=True)
            raise
    print("all jobs of this selection are done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
