"""Stage 5: deep-learning comparators of the confirmation, primary split (D25). Resumable.

Runs in the deep-learning environment:
    .venv-dl\\Scripts\\python.exe tools\\s5_30_dl_run.py [--dataset dff irpd spr] [--max-hours 10]
    .venv-dl\\Scripts\\python.exe tools\\s5_30_dl_run.py --plan
    .venv-dl\\Scripts\\python.exe tools\\s5_30_dl_run.py --source <folder> --out <folder> --quick    smoke test

Official results go to results/confirm/deep/ and are written only on Windows, from a committed
state of src/ and tools/ that contains the tag prereg-v2, after tools/s5_31_dl_check.py passed
here with the same code. No accuracy on test rows is printed; the validation RMSE of the
configuration choice is. Exit codes: 0 done, 2 time limit reached (run again), 1 stopped or failed.

Jobs per dataset: <model>_select (four configurations, seed 42), <model>_seed<s> (refit with
five seeds), chronos_part<k> (pieces of 2,000 test windows). Models per dataset:
`confirm_deep.MODELS` (LSTM on SPR only).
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
from arlrx2 import confirm as C                                    # noqa: E402
from arlrx2 import confirm_deep as CDL                             # noqa: E402
from arlrx2 import deep as D                                       # noqa: E402
from arlrx2 import guard                                           # noqa: E402
from arlrx2.paths import RESULTS, ROOT                             # noqa: E402

OFFICIAL = RESULTS / "confirm" / "deep"


def git(*a) -> str:
    r = subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "?"


def root_dir(source, out) -> Path:
    if out is not None:
        return Path(out).resolve()
    if platform.system() == "Windows" and source is None:
        return OFFICIAL
    return RESULTS / f"_quick_confirm_deep_{platform.system().lower()}"


def check_state() -> str:
    f = RESULTS / "confirm" / f"dl_check_{platform.system().lower()}.json"
    if not f.exists():
        return f"{f.name} does not exist: run tools/s5_31_dl_check.py first"
    o = json.loads(f.read_text(encoding="utf-8"))
    if o.get("code") != CDL.code_hash() or not o.get("all_ok"):
        return "the deep-learning checks failed or were made with other code: run tools/s5_31_dl_check.py again"
    same = subprocess.run(["git", "--no-optional-locks", "diff", "--quiet", str(o.get("commit")), "HEAD", "--", "src", "tools"],
                          cwd=ROOT, capture_output=True)
    return "" if same.returncode == 0 else "src/ or tools/ changed since the deep-learning checks"


def jobs(dataset: str, models) -> list:
    out = []
    for m in models:
        out += ([f"{m}_select"] + [f"{m}_seed{s}" for s in D.SEEDS]) if m != "chronos" else ["chronos"]
    return out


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
    ap.add_argument("--dataset", nargs="*", default=list(CDL.DATASETS), choices=CDL.DATASETS)
    ap.add_argument("--models", nargs="*", default=["tide", "nhits", "lstm", "chronos"])
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quick", action="store_true", help="30 training steps, two grid entries (only with --source)")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--check-ok", action="store_true", help="only report whether the deep-learning checks are valid here")
    a = ap.parse_args()
    if a.check_ok:
        why = check_state()
        print("deep-learning checks valid" if not why else f"deep-learning checks needed: {why}")
        return int(bool(why))
    if (a.quick or a.out) and a.source is None:
        print("--quick and --out are only for dummy archives (--source)")
        return 1
    warnings.filterwarnings("ignore")
    root, t0 = root_dir(a.source, a.out), time.time()
    store = D.DeepStore(root)
    commit, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "--untracked-files=all", "--", "src", "tools")
    official = root == OFFICIAL
    if a.source is None and not a.plan:
        unlocked, reason = guard.confirmation_status()
        if not unlocked:
            print(f"stopped: the data are locked ({reason})")
            return 1
    if official and not a.plan:
        why = (f"src/ or tools/ is not committed:\n{dirty}" if dirty else "") or check_state()
        if why:
            print(f"stopped: {why}")
            return 1
    todo = [(ds, j) for ds in CDL.DATASETS if ds in a.dataset
            for j in jobs(ds, [m for m in CDL.MODELS[ds] if m in a.models]) if not (j != "chronos" and store.has(ds, j))]
    print(f"{len(todo)} jobs open (Chronos counted once per dataset); output {root}", flush=True)
    if a.plan:
        return 0
    root.mkdir(parents=True, exist_ok=True)
    steps = 30 if a.quick else D.MAX_STEPS
    code, cell, frame = CDL.code_hash(), None, None
    for ds, j in todo:
        if (time.time() - t0) / 3600 >= a.max_hours:
            print("time limit reached; run the same command again to continue", flush=True)
            return 2
        base = dict(dataset=ds, commit=commit, dirty=bool(dirty), code=code)
        try:
            if cell is None or cell.name != ds:
                cell = frame = None
                cell = C.make_cell(C.load(ds, a.source), "primary")
            if j == "chronos":
                rows = D.test_index(cell, D.chronos_sample(cell))
                n = int(np.ceil(len(rows) / D.CHUNK))
                pipe, Yf = None, D.filled_target(cell)[0]
                for k in range(n):
                    name = f"chronos_part{k}"
                    if store.has(ds, name):
                        continue
                    if (time.time() - t0) / 3600 >= a.max_hours:
                        print("time limit reached; run the same command again to continue", flush=True)
                        return 2
                    pipe = pipe or D.load_chronos()
                    t1 = time.time()
                    r = rows.iloc[k * D.CHUNK:(k + 1) * D.CHUNK]
                    f = D.chronos_predict(pipe, D.chronos_inputs(cell, r, Yf))
                    meta = dict(job=name, part=k, parts=n, sampled=D.chronos_sample(cell) is not None, n_rows=len(r),
                                minutes=round((time.time() - t1) / 60, 3), confirm_code=code)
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
                cfgs = CDL.grid(model, cell.panel.freq)[:2] if a.quick else None
                s = CDL.neural_select(cell, model, df, covs, max_steps=steps, cfgs=cfgs)
                b = s["results"][s["best"]]
                meta = dict(job=j, model=model, results=s["results"], best=b["cfg"], best_steps=b["steps"], covariates=covs,
                            minutes=round((time.time() - t1) / 60, 3), confirm_code=code)
                store.save(ds, j, meta)
                print(f"{ds} {j}: " + "; ".join(f"{r['cfg']} val RMSE {r['val_rmse']:.4f}, {r['steps']} steps" for r in s["results"]), flush=True)
            else:
                sel = store.load(ds, f"{model}_select")["meta"]
                seed = int(j.split("seed")[1])
                f = CDL.neural_final(cell, model, df, covs, sel["best"], sel["best_steps"], seed)
                meta = dict(job=j, model=model, seed=seed, cfg=sel["best"], steps=sel["best_steps"],
                            minutes=round((time.time() - t1) / 60, 3), confirm_code=code)
                store.save(ds, j, meta, forecast=f.astype(np.float32))
            log(root, dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), job=j, status="ok", runtime_min=meta["minutes"], **base))
            print(f"{ds} {j}: {meta['minutes']} min, total {(time.time() - t0) / 3600:.2f} h", flush=True)
        except Exception:
            (root / "last_failure.txt").write_text(f"{ds} {j}\n{traceback.format_exc()}", encoding="utf-8")
            log(root, dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), job=j, status="failed", runtime_min="", **base))
            print(f"{ds} {j}: FAILED, see {root / 'last_failure.txt'}", flush=True)
            return 1
    print("all deep-learning jobs of this selection are done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
