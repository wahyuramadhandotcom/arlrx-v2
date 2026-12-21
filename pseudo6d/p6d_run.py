"""Step 6d (decision D27): the confirmation chain on pseudo-confirmation data built from the
development data (pseudo6d/p6d_data.py). Exploratory: nothing here may change a hypothesis or
a rule fixed in D26b.

    pseudo6d\\p6d_run.bat [hours]                  official run on the reference machine, resumable
                                                   (runs pseudo6d/p6d_check.py first if its record is not valid)
    python pseudo6d/p6d_run.py all [hours]         the same: build, trees, analyse, precision, rerun-test
    python pseudo6d/p6d_run.py build | trees [--max-hours h] | analyse | precision | rerun-test
    ... --quick                                    code tests: small caps, tiny grid, 200 replicates,
                                                   output results/_quick_pseudo6d_<os>/ (git-ignored)

Run unchanged, imported as modules: tools/s5_10_confirm_run.py (tree jobs, full grid and
seeds), tools/s5_20_confirm_analyse.py (registered analysis: 2,000 replicates, Holm over nine
tests, claims across datasets), tools/s5_90_compare_rerun.py (completeness and re-run
tolerance). While this process runs, and nowhere on disk,
  1. arlrx2.confirm.load returns the pseudo datasets; the scripts get --source so that they
     never ask the guard to open data/confirm/;
  2. arlrx2.confirm_deep.MODELS and DATASETS are empty: no deep-learning comparator in 6d (D27);
  3. inside s5_90 the call of s5_20 goes to the analysis of this script;
  4. ARLRX2_FORCE_LOCK=1 for this process and its children, and an audit hook stops the process
     if any file under data/confirm/ is opened.
Before every step the code hashes must equal those checked on the reference machine (fit
fe66a54f2945, deep learning 52fe5f6f83e0, evaluation 1ae2581927c7) and src/ and tools/ must be
committed. The official run (Windows, not --quick) also needs pseudo6d/ committed and the checks
pseudo6d/p6d_check.py passed on this machine at this code (results/pseudo6d/p6d_check_windows.json).

Steps and outputs (official root results/pseudo6d/; jobs and caches git-ignored):
  build       cache_data/ (datasets), datasets/<name>.json, README.md, mapping.json
  trees       trees/ (jobs/, cache_s1/, run_log.csv): the 249 jobs of the registered plan
  analyse     analysis/ (decision.json, hypotheses.csv, report.md, ...), as s5_20 writes them
  precision   precision/: one-sided limits and interval widths of H1-H3 for 25 ... 500 series
              (random subsets of series, no refit), plus the full set, which must equal the analysis
  rerun-test  rerun_trees/ (copy of the jobs without dff), rerun_test/: s5_90 on the incomplete
              copy (expected exit 2), dff refitted in the copy, s5_90 again (expected exit 0 and
              the tolerance of D26b met); steps.json
Exit codes: 0 done, 2 time limit reached (start again), 1 stopped or failed.
"""
from __future__ import annotations

import os

os.environ["ARLRX2_FORCE_LOCK"] = "1"                                   # before anything else

import argparse                                                          # noqa: E402
import hashlib                                                           # noqa: E402
import importlib.util                                                    # noqa: E402
import json                                                              # noqa: E402
import platform                                                          # noqa: E402
import shutil                                                            # noqa: E402
import subprocess                                                        # noqa: E402
import sys                                                               # noqa: E402
import time                                                              # noqa: E402
import warnings                                                          # noqa: E402
from pathlib import Path                                                 # noqa: E402

import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from arlrx2 import ablation_eval as E                                   # noqa: E402
from arlrx2 import confirm as C                                         # noqa: E402
from arlrx2 import confirm_deep as CDL                                  # noqa: E402
from arlrx2 import confirm_eval as CE                                   # noqa: E402
from arlrx2 import guard                                                # noqa: E402
from arlrx2.ablation_fit import JobStore                                # noqa: E402
from arlrx2.paths import CONFIRM, RESULTS                               # noqa: E402
import p6d_data as PD                                                   # noqa: E402

EXPECTED = dict(fit="fe66a54f2945", deep="52fe5f6f83e0", eval="1ae2581927c7")   # D25a, D26a
SIZES = (25, 50, 100, 200, 300, 500)
N_SUBSETS, SEED_PREC = 20, 20261221
QUICK_BOOT, QUICK_SUBSETS = 200, 2
WIN = platform.system() == "Windows"
T0 = time.time()


# ------------------------------------------------------------------------------ safety
def _audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            p = Path(os.fsdecode(args[0])).resolve()
        except (OSError, ValueError):
            return
        if p == CONFIRM.resolve() or CONFIRM.resolve() in p.parents:
            raise PermissionError(f"step 6d must not open confirmation data: {p}")


sys.addaudithook(_audit)


def git(*a) -> str:
    r = subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "?"


def tool(name: str):
    """A script of tools/ as a module, unchanged."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def codes() -> dict:
    return dict(fit=C.fit_code(), deep=CDL.code_hash(), eval=tool("s5_20_confirm_analyse").eval_code())


def root_of(quick: bool) -> Path:
    if WIN and not quick:
        return RESULTS / "pseudo6d"
    return RESULTS / f"_quick_pseudo6d_{platform.system().lower()}"


def marker(root: Path) -> Path:
    return root / "SOURCE_IS_PSEUDO_DEVELOPMENT_DATA"                    # never read: confirm.load is replaced


def preflight(quick: bool) -> str:
    """Empty if this step may run, else the reason."""
    if guard.confirmation_status()[0]:
        return "the confirmation data are not locked in this process"
    c = codes()
    if c != EXPECTED:
        return f"code hashes {c} differ from those checked on the reference machine {EXPECTED}"
    dirty = git("status", "--porcelain", "--untracked-files=all", "--", "src", "tools")
    if dirty:
        return f"src/ or tools/ is not committed:\n{dirty}"
    if WIN and not quick:
        dirty = git("status", "--porcelain", "--untracked-files=all", "--", "pseudo6d")
        if dirty:
            return f"pseudo6d/ is not committed:\n{dirty}"
        f = RESULTS / "pseudo6d" / "p6d_check_windows.json"
        if not f.exists():
            return "pseudo6d/p6d_check.py has not been run on this machine"
        o = json.loads(f.read_text(encoding="utf-8"))
        if not o.get("all_ok") or not o.get("pseudo6d_committed") or o.get("end_to_end_resumed_from_earlier_steps"):
            return "pseudo6d/p6d_check.py did not pass here from a committed pseudo6d/ (or it resumed earlier steps)"
        r = subprocess.run(["git", "--no-optional-locks", "diff", "--quiet", str(o.get("commit")), "HEAD", "--", "src", "tools", "pseudo6d"],
                           cwd=ROOT, capture_output=True)
        if r.returncode != 0:
            return "src/, tools/ or pseudo6d/ changed since the commit of the checks"
    return ""


def patch(root: Path, quick: bool) -> None:
    C.load = lambda name, source=None: PD.load(name, root / "cache_data", quick)
    CDL.MODELS = {}
    CDL.DATASETS = ()


def record(root: Path, step: str, status, **kw) -> None:
    root.mkdir(parents=True, exist_ok=True)
    f = root / "run_info.json"
    o = json.loads(f.read_text(encoding="utf-8")) if f.exists() else dict(note=PD.NOTE, sessions=[])
    o["sessions"].append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), step=step, status=status, commit=git("rev-parse", "--short", "HEAD"),
                              codes=codes(), platform=platform.platform(), python=platform.python_version(),
                              minutes=round((time.time() - T0) / 60, 2), **kw))
    f.write_text(json.dumps(o, indent=1, default=str), encoding="utf-8", newline="\n")


def hours_left(a) -> float:
    return max(0.0, a.max_hours - (time.time() - T0) / 3600)


# ------------------------------------------------------------------------------- steps
def step_build(a, root: Path) -> int:
    out = root / "datasets"
    out.mkdir(parents=True, exist_ok=True)
    cuts = {s: PD.stage3_cut(s) for s in PD.CUT}
    for s, c in cuts.items():
        if c is not None and c != PD.CUT[s]:
            print(f"stopped: cut of {s} is {PD.CUT[s]}, but the Stage 3 jobs start validation on {c}")
            return 1
    for name in C.DATASETS:
        d = C.load(name)
        last = str((d.panel.dates()[-1] + pd.Timedelta(days=6 if d.panel.freq == "W" else 0)).date())   # last day of the last period
        src = "m5" if name in ("dff", "irpd") else "favorita"
        if not last < PD.CUT[src]:
            print(f"stopped: {name} ends on {last}, not before the cut {PD.CUT[src]}")
            return 1
        (out / f"{name}.json").write_text(json.dumps(d.info, indent=1, default=str), encoding="utf-8", newline="\n")
        print(f"{name}: {d.panel.shape[1]} series, {d.panel.shape[0]} periods, ends {last}", flush=True)
    mapping = dict(note=PD.NOTE, decision="D27", sources=PD.SOURCE, cut=PD.CUT, cut_in_stage3_jobs=cuts,
                   spr_pandemic_dates=PD.pandemic_dates(), caps=PD.QUICK_CAP if a.quick else dict(PD.CD.CAP),
                   selection=dict(min_share=PD.CD.MIN_SHARE, window=PD.CD.WINDOW, seed=PD.CD.PERM_SEED),
                   deep_learning="not run in 6d (D27)")
    (root / "mapping.json").write_text(json.dumps(mapping, indent=1, default=str), encoding="utf-8", newline="\n")
    (root / "README.md").write_text(README.format(note=PD.NOTE, **{k.replace("_", ""): v for k, v in PD.SOURCE.items()},
                                                  m5=PD.CUT["m5"], fav=PD.CUT["favorita"]), encoding="utf-8", newline="\n")
    return 0


def step_trees(a, root: Path, trees: Path = None, datasets=None) -> int:
    S10 = tool("s5_10_confirm_run")
    argv = ["s5_10", "--source", str(marker(root)), "--out", str(trees or root / "trees"), "--max-hours", f"{hours_left(a):.4f}"]
    if a.quick:
        argv.append("--quick")
    if datasets:
        argv += ["--dataset", *datasets]
    sys.argv = argv
    return S10.main()


def n_boot(a) -> int:
    return QUICK_BOOT if a.quick else CE.N_BOOT


def step_analyse(a, root: Path) -> int:
    S20 = tool("s5_20_confirm_analyse")
    sys.argv = ["s5_20", "--source", str(marker(root)), "--trees", str(root / "trees"), "--deep", str(root / "deep"),
                "--out", str(root / "analysis"), "--n-boot", str(n_boot(a))]
    return S20.main()


def step_precision(a, root: Path) -> int:
    """Precision planning for prereg-v2: limits of H1-H3 for subsets of series (no refit)."""
    store, cache = JobStore(root / "trees"), root / "trees" / "cache_s1"
    nb, K = n_boot(a), (QUICK_SUBSETS if a.quick else N_SUBSETS)
    out = root / "precision"
    man = root / "analysis" / "jobs_manifest.csv"
    key = hashlib.sha256(b"".join([man.read_bytes() if man.exists() else b"", Path(__file__).read_bytes().replace(b"\r\n", b"\n"),
                                   json.dumps([nb, K, SIZES, SEED_PREC, codes()]).encode()])).hexdigest()[:16]
    if (out / "key.txt").exists() and (out / "key.txt").read_text().strip() == key and (out / "precision.md").exists():
        print("precision table up to date", flush=True)
        return 0
    ets_jobs = max(1, (os.cpu_count() or 1) - 1)
    rows = []
    for ds in CE.PRIMARY:
        d, parts = C.load(ds), {}
        for sp in C.splits_of(ds):
            cell = C.make_cell(d, sp)
            fc, _ = CE.cell_forecasts(cell, store, cache, ets_jobs)
            parts[sp] = (E.counts(cell), {k: E.sse_cells(cell, fc[k][0]) for k in ["full"] + [h["comparator"] for h in CE.HYPOTHESES.values()]})
        U = d.panel.shape[1]
        rng = np.random.default_rng(SEED_PREC)
        for n in sorted({x for x in SIZES if x < U} | {U}):
            subsets = [np.arange(U)] if n == U else [np.sort(rng.choice(U, n, replace=False)) for _ in range(K)]
            for k, idx in enumerate(subsets):
                for h, spec in CE.HYPOTHESES.items():
                    pts, reps = [], []
                    for sp, (N, S) in parts.items():
                        wu, wb = E.draws(n, N.shape[1], n_boot=nb, seed=CE.SEED_BOOT)
                        r = CE.paired(S["full"][idx], S[spec["comparator"]][idx], N[idx], wu, wb)
                        pts.append(r["geo"])
                        reps.append(r["geo_r"])
                    est, raw = float(np.mean(pts)), np.mean(reps, axis=0)
                    rep = CE.conservative(raw)
                    up, uh = CE.upper_limit(rep, CE.ALPHA), CE.upper_limit(rep, CE.ALPHA / (len(CE.HYPOTHESES) * len(CE.PRIMARY)))
                    lo, hi = np.nanpercentile(raw, [2.5, 97.5])
                    rows.append(dict(dataset=ds, hypothesis=h, n_series=n, full_set=n == U, subset=k, estimate_pct=CE.pct(est),
                                     upper_pct=CE.pct(up), to_upper_pp=CE.pct(up) - CE.pct(est), upper_holm_worst_pct=CE.pct(uh),
                                     to_upper_holm_worst_pp=CE.pct(uh) - CE.pct(est), width95_pp=CE.pct(hi) - CE.pct(lo),
                                     p_one_sided=float(np.mean(rep >= spec["bound"])), n_rep_undefined=int((~np.isfinite(raw)).sum())))
        print(f"{ds}: precision done", flush=True)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(out / "precision.csv", index=False, lineterminator="\n")
    summ = (df.groupby(["dataset", "hypothesis", "n_series", "full_set"], as_index=False)
              .agg(subsets=("subset", "size"), to_upper_pp=("to_upper_pp", "median"),
                   to_upper_holm_worst_pp=("to_upper_holm_worst_pp", "median"), width95_pp=("width95_pp", "median")))
    summ.round(4).to_csv(out / "precision_summary.csv", index=False, lineterminator="\n")
    check = {}
    h = root / "analysis" / "hypotheses.csv"
    if h.exists():
        H = pd.read_csv(h)
        H = H[H.analysis == "decisive"].set_index(["hypothesis", "dataset"])
        F = df[df.full_set].set_index(["hypothesis", "dataset"])
        check = {c: float(np.max(np.abs(F[c].to_numpy() - H.loc[F.index, c].to_numpy()))) for c in ("estimate_pct", "upper_pct", "p_one_sided")}
    L = ["# Step 6d: precision planning on pseudo-confirmation data (exploratory, D27)", "", PD.NOTE + ".", "",
         "Distance from the estimate to the one-sided 95 % limit (percentage points; the registered test needs the limit "
         "below the bound), the same at the Holm worst case (alpha / 9), and the width of the two-sided 95 % interval. Median "
         f"over {K} random subsets of series per size; the series were not refitted, so the subsets only approximate datasets "
         f"of that size. Decisive analysis (mean of the primary split and four origins), {nb} replicates.", "",
         summ.round(2).to_markdown(index=False), "",
         "Full-set rows against `analysis/hypotheses.csv` (largest absolute difference): "
         + (json.dumps(check) if check else "analysis not available"), ""]
    (out / "precision.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    if check and max(check.values()) > 1e-5:
        print(f"stopped: the full-set precision rows differ from the analysis {check}")
        return 1
    (out / "key.txt").write_text(key + "\n", encoding="utf-8", newline="\n")
    return 0


def _s520_redirect(script, *args) -> int:
    if Path(str(script)).name != "s5_20_confirm_analyse.py":
        raise RuntimeError(f"unexpected call from s5_90: {script}")
    cmd = [sys.executable, "-W", "ignore", str(Path(__file__)), "_s520", *map(str, args)]
    print("> " + " ".join(cmd[3:]), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def step_rerun_test(a, root: Path) -> int:
    copy, out = root / "rerun_trees", root / "rerun_test"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "steps.json"
    steps = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    save = lambda: f.write_text(json.dumps(steps, indent=1), encoding="utf-8", newline="\n")  # noqa: E731
    if "copied" not in steps:
        n = 0
        for p in sorted((root / "trees" / "jobs").glob("*/*/*.npz")):
            if p.parts[-3] != "dff":
                q = copy / "jobs" / p.parts[-3] / p.parts[-2] / p.name
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, q)
                n += 1
        m = 0
        for p in sorted((root / "trees" / "cache_s1").glob("*")):
            if p.is_file() and not p.name.startswith("dff_"):
                (copy / "cache_s1").mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, copy / "cache_s1" / p.name)
                m += 1
        steps["copied"] = dict(jobs=n, stage1_cache_files=m, left_out="every dff job and dff stage-one cache file")
        save()
    S90 = tool("s5_90_compare_rerun")
    S90.run = _s520_redirect
    argv = ["s5_90", "--out", str(out), "--source", str(marker(root)), "--trees", str(copy), "--deep", str(root / "deep"),
            "--reference", str(root / "analysis"), "--n-boot", str(n_boot(a))]
    if "incomplete" not in steps:
        sys.argv = argv
        r = S90.main()
        tj = json.loads((out / "completeness.json").read_text(encoding="utf-8"))["tree_jobs"]
        steps["incomplete"] = dict(exit_code=r, expected=2, ok=r == 2, tree_jobs_expected=tj["expected"], tree_jobs_missing=len(tj["missing"]))
        save()
    if "refit" not in steps or steps["refit"]["exit_code"] != 0:
        r = step_trees(a, root, trees=copy, datasets=["dff"])
        steps["refit"] = dict(exit_code=r, dataset="dff")
        save()
        if r:
            return r
    sys.argv = argv
    r = S90.main()
    comp = json.loads((out / "comparison.json").read_text(encoding="utf-8")) if (out / "comparison.json").exists() else None
    steps["complete"] = dict(exit_code=r, expected=0, comparison=comp,
                             ok=r == 0 and bool(comp and comp.get("reproduced")))
    save()
    ok = steps["incomplete"]["ok"] and steps["complete"]["ok"]
    print(f"re-run test: exit {steps['incomplete']['exit_code']} on the incomplete copy (expected 2), exit {r} when complete; "
          f"{'REPRODUCED' if comp and comp.get('reproduced') else 'not reproduced'}", flush=True)
    return 0 if ok else 1


README = """# Step 6d: pseudo-split on the development data (D27)

**{note}.** Nothing in this folder is a result of the confirmation. The dataset names below are
those of the confirmation datasets only so that the registered code runs its dataset-specific
rules; the data come from the development datasets:

| name | built from |
|---|---|
| dff | {dff} |
| irpd | {irpd} |
| spr | {spr} |
| spr_pandemic | {sprpandemic} |

Cut: M5 data end before {m5}, Favorita data before {fav} (first validation day of the primary
split of Stage 3). Code: `pseudo6d/`, documentation `docs/stage5_pseudo_split.md`. These results
are exploratory; they do not change any hypothesis or rule of D26b.
"""

STEPS = {"build": step_build, "trees": step_trees, "analyse": step_analyse, "precision": step_precision, "rerun-test": step_rerun_test}


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "_s520":                      # called by s5_90 (patched)
        quick = os.environ.get("P6D_QUICK") == "1"
        root = root_of(quick)
        why = preflight(quick)
        if why:
            print(f"stopped: {why}")
            return 1
        patch(root, quick)
        warnings.filterwarnings("ignore")
        S20 = tool("s5_20_confirm_analyse")
        sys.argv = ["s5_20", *sys.argv[2:]]
        return S20.main()
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all", "check-ok", *STEPS])
    ap.add_argument("hours", nargs="?", type=float, help="time limit of this session (all)")
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--quick", action="store_true", help="code tests only")
    a = ap.parse_args()
    if a.hours is not None:
        a.max_hours = a.hours
    warnings.filterwarnings("ignore")
    os.environ["P6D_QUICK"] = "1" if a.quick else "0"                  # read by the analysis called from s5_90
    root = root_of(a.quick)
    why = preflight(a.quick)
    if a.step == "check-ok":
        print("step 6d may run" if not why else f"not yet: {why}")
        return int(bool(why))
    if why:
        print(f"stopped: {why}")
        return 1
    patch(root, a.quick)
    todo = list(STEPS) if a.step == "all" else [a.step]
    for s in todo:
        print(f"\n== step 6d: {s} ==", flush=True)
        r = STEPS[s](a, root)
        record(root, s, r)
        if r == 2:
            print("time limit of this session reached; start the same command again to continue")
            return 2
        if r:
            print(f"stopped in step {s}")
            return 1
        if s in ("trees", "analyse") and hours_left(a) <= 0 and s != todo[-1]:
            print("time limit of this session reached; start the same command again to continue")
            return 2
    print(f"\nstep 6d: {', '.join(todo)} done; output {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
