"""Comparison of a re-run of the confirmation with the results of the reference machine (D26).

    python tools/s5_90_compare_rerun.py --out results/rerun_<name> [--reference <analysis folder>]
        on the machine of the re-run, called by tools/r1_rerun_confirm.bat after each session
    python tools/s5_90_compare_rerun.py --rerun results/coauthor_reruns/<name> [--reference results/confirm/analysis]
        comparison only, for the corresponding author

On the machine of the re-run:
  1. completeness: every tree job (results/confirm/trees) and every deep-learning job
     (results/confirm/deep) of the registered plan must exist with the code now in src/. A
     session stopped by its time limit leaves jobs open: the script writes completeness.json
     and ends with exit code 2 (run tools/r1_rerun_confirm.bat again);
  2. the registered analysis on this machine's jobs (tools/s5_20_confirm_analyse.py, after
     tools/s5_21_analysis_check.py if needed); its tables are copied to <out>/analysis/, with
     the run logs, the data manifests, the code-check records and the dataset records;
  3. the comparison with the reference results: the folder --reference, otherwise
     results/confirm/analysis of the public repository (git fetch; branches main, master).
     Without reference results the folder is complete for sending, and the corresponding
     author makes the comparison with the second form of the command.

Tolerance (proposal of D26, fixed in prereg-v2): the re-run reproduces the reference results if
  (a) both analyses are complete and were made with the same fitting, deep-learning and
      evaluation code and the same bootstrap settings;
  (b) the data are identical: every cell has the same dates, numbers of rows and series, and
      the dataset records (selected series, selection counts, covariates) are equal;
  (c) the nine registered decisions are identical;
  (d) for every tree-based forecast (every configuration and every tree-based comparator line,
      every cell) the panel RMSE differs by at most TOL_PANEL (0.5 %) in relative terms.
Deep-learning comparators are reported but not judged (training on CPU threads is not
reproducible bit by bit across machines).

Exit codes: 0 done (whether or not the tolerance is met; see comparison.md), 2 jobs missing,
1 stopped or failed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arlrx2 import confirm_eval as CE                                   # noqa: E402
from arlrx2.paths import RESULTS                                        # noqa: E402

TOL_PANEL = 0.005
ANALYSIS_FILES = ("decision.json", "hypotheses.csv", "hypotheses_by_split.csv", "cells.csv", "comparators.csv", "secondary.csv",
                  "factorial.csv", "gates.csv", "cells_info.csv", "datasets.json", "jobs_manifest.csv", "report.md")
NEEDED = ("decision.json", "hypotheses.csv", "cells.csv", "comparators.csv", "cells_info.csv", "datasets.json")
DEEP_LINES = set(CE.DEEP_NAMES.values())
TREES, DEEP, OFFICIAL = RESULTS / "confirm" / "trees", RESULTS / "confirm" / "deep", RESULTS / "confirm" / "analysis"


def git(*a) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True)


def run(*args) -> int:
    print("> " + " ".join(str(a) for a in args), flush=True)
    return subprocess.run([sys.executable, "-W", "ignore", *map(str, args)], cwd=ROOT).returncode


# ------------------------------------------------------------------------- comparison
def _read(folder: Path):
    dec = json.loads((folder / "decision.json").read_text(encoding="utf-8"))
    t = {n: pd.read_csv(folder / f"{n}.csv") for n in ("hypotheses", "cells", "comparators", "cells_info")}
    t["datasets"] = json.loads((folder / "datasets.json").read_text(encoding="utf-8"))
    return dec, t


def compare(rerun: Path, reference: Path):
    """(summary dict, table of every compared quantity)."""
    da, A = _read(rerun)
    db, B = _read(reference)
    rows = []
    same_code = all(da.get(k) == db.get(k) for k in ("fit_code", "deep_code", "eval_code", "n_boot", "seed"))
    complete = bool(da.get("complete")) and bool(db.get("complete"))
    for k in ("fit_code", "deep_code", "eval_code", "n_boot", "seed", "complete"):
        rows.append(dict(table="settings", item=k, reference=str(db.get(k)), rerun=str(da.get(k)), ok=da.get(k) == db.get(k)))

    ia, ib = (x["cells_info"].drop(columns=["deep_lines"], errors="ignore").sort_values(["dataset", "split"]).reset_index(drop=True)
              for x in (A, B))
    same_info = ia.shape == ib.shape and ia.astype(str).equals(ib.astype(str))
    same_sets = A["datasets"] == B["datasets"]
    rows.append(dict(table="data", item="cells_info.csv (dates, rows, series of every cell)", ok=same_info))
    rows.append(dict(table="data", item="datasets.json (selected series, selection counts, covariates)", ok=same_sets))

    h = ["hypothesis", "dataset"]
    ha, hb = (x["hypotheses"][x["hypotheses"].analysis == "decisive"].set_index(h) for x in (A, B))
    decisions_same = len(ha) == len(hb) == len(CE.HYPOTHESES) * len(CE.PRIMARY)
    for k in hb.index:
        ra, rb = (ha.loc[k] if k in ha.index else None), hb.loc[k]
        ok = ra is not None and str(ra.supported) == str(rb.supported)
        decisions_same &= ok
        rows.append(dict(table="decision", dataset=k[1], item=k[0], reference=str(rb.supported),
                         rerun=None if ra is None else str(ra.supported), ok=ok,
                         estimate_reference_pct=rb.estimate_pct, estimate_rerun_pct=None if ra is None else ra.estimate_pct,
                         p_holm_reference=rb.p_holm, p_holm_rerun=None if ra is None else ra.p_holm))

    def rel(table, keys, col, judged):
        a, b = A[table].set_index(keys), B[table].set_index(keys)
        out = []
        for k in b.index.union(a.index):
            va, vb = (a.loc[k, col] if k in a.index else np.nan), (b.loc[k, col] if k in b.index else np.nan)
            r = float(va / vb - 1) if np.isfinite(va) and np.isfinite(vb) and vb > 0 else np.nan
            j = judged(k)
            out.append(dict(table=table, dataset=k[0], split=k[1], item=" | ".join(map(str, k[2:])), reference=vb, rerun=va,
                            rel_diff_pct=r * 100 if np.isfinite(r) else np.nan, judged=j,
                            ok=(np.isfinite(r) and abs(r) <= TOL_PANEL) if j else None))
        return out

    rows += rel("cells", ["dataset", "split", "config"], "panel_rmse", lambda k: True)
    rows += rel("comparators", ["dataset", "split", "comparator", "reference"], "comparator_panel_rmse", lambda k: k[2] not in DEEP_LINES)
    t = pd.DataFrame(rows)
    j = t[t.table.isin(["cells", "comparators"]) & (t.judged == True)]                    # noqa: E712
    within = bool(len(j)) and bool(j.ok.astype(bool).all())
    worst = float(np.nanmax(np.abs(j.rel_diff_pct))) if len(j) else np.nan
    d = t[t.table.isin(["cells", "comparators"]) & (t.judged == False)]                   # noqa: E712
    summary = dict(reproduced=bool(same_code and complete and same_info and same_sets and decisions_same and within),
                   same_code_and_settings=same_code, both_complete=complete, same_data=bool(same_info and same_sets),
                   decisions_identical=bool(decisions_same), tree_rows_within_tolerance=within, tolerance_pct=TOL_PANEL * 100,
                   n_tree_rows=int(len(j)), worst_tree_rel_diff_pct=worst,
                   worst_deep_rel_diff_pct=float(np.nanmax(np.abs(d.rel_diff_pct))) if len(d) else None,
                   reference_commit=db.get("commit"), rerun_commit=da.get("commit"), reference_platform=db.get("platform"),
                   rerun_platform=da.get("platform"))
    return summary, t


def write_comparison(out: Path, summary: dict, table: pd.DataFrame, source: str) -> None:
    summary = dict(summary, reference_source=source)
    out.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(out / "comparison.csv", index=False, lineterminator="\n")
    (out / "comparison.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8", newline="\n")
    verdict = "REPRODUCED within the tolerance" if summary["reproduced"] else "NOT reproduced within the tolerance"
    bad = table[(table.ok == False)]                                                   # noqa: E712
    L = ["# Re-run against the reference machine", "", f"**{verdict}** (D26; reference: {source}).", "",
         *(f"- {k}: {v}" for k, v in summary.items() if k != "reference_source"), "",
         "## Quantities outside the tolerance or not identical", "",
         bad.to_markdown(index=False, floatfmt=".4f") if len(bad) else "(none)", "", "Full table: `comparison.csv`.", ""]
    (out / "comparison.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(f"{verdict}; worst tree-based difference {summary['worst_tree_rel_diff_pct']:.4f} %; details in {out / 'comparison.md'}")


# ----------------------------------------------------------------------- reference
def reference_from_git(dest: Path):
    """Analysis of the reference machine from the public repository, or None."""
    git("fetch", "--quiet", "origin")
    for ref in ("origin/main", "origin/master"):
        if git("cat-file", "-e", f"{ref}:results/confirm/analysis/decision.json").returncode != 0:
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for f in NEEDED:
            r = subprocess.run(["git", "--no-optional-locks", "show", f"{ref}:results/confirm/analysis/{f}"], cwd=ROOT, capture_output=True)
            if r.returncode != 0:
                return None
            (dest / f).write_bytes(r.stdout)
        return f"{ref} at {git('rev-parse', '--short', ref).stdout.strip()}"
    return None


# ------------------------------------------------------------------------------ main
def rerun_side(a) -> int:
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    trees, deep = (a.trees or TREES).resolve(), (a.deep or DEEP).resolve()
    st_t, st_d = CE.tree_status(trees), CE.deep_status(deep)
    status = dict(tree_jobs=dict(expected=st_t["expected"], done=st_t["done"], missing=st_t["missing"], stale=st_t["stale"]),
                  deep_jobs=dict(expected=st_d["expected"], done=st_d["done"], missing=st_d["missing"], stale=st_d["stale"]),
                  fit_code=st_t["code"], deep_code=st_d["code"], commit=git("rev-parse", "--short", "HEAD").stdout.strip())
    (out / "completeness.json").write_text(json.dumps(status, indent=1), encoding="utf-8", newline="\n")
    print(f"tree jobs {st_t['done']} of {st_t['expected']}, deep-learning jobs {st_d['done']} of {st_d['expected']}", flush=True)
    if st_t["stale"] or st_d["stale"]:
        print("stopped: some jobs were made with other code; see completeness.json")
        return 1
    if st_t["missing"] or st_d["missing"]:
        print(f"{len(st_t['missing'])} tree and {len(st_d['missing'])} deep-learning jobs are still open: run the same command again")
        return 2

    work = OFFICIAL
    if a.source is not None:                                          # code tests
        work = out / "_analysis_work"
        r = run(ROOT / "tools" / "s5_20_confirm_analyse.py", "--source", a.source.resolve(), "--trees", trees, "--deep", deep, "--out", work,
                "--n-boot", a.n_boot)
    else:
        if run(ROOT / "tools" / "s5_20_confirm_analyse.py", "--check-ok"):
            if run(ROOT / "tools" / "s5_21_analysis_check.py"):
                print("stopped: the analysis checks failed; see results/confirm/analysis_check_*.json")
                return 1
        r = run(ROOT / "tools" / "s5_20_confirm_analyse.py")
    if r != 0:
        print("stopped: the analysis did not finish")
        return 1
    dst = out / "analysis"
    dst.mkdir(exist_ok=True)
    for f in ANALYSIS_FILES:
        shutil.copy2(work / f, dst / f)
    if a.source is None:
        for src, name in ((TREES / "run_log.csv", "trees_run_log.csv"), (DEEP / "run_log.csv", "deep_run_log.csv")):
            if src.exists():
                shutil.copy2(src, out / name)
        for f in [*sorted((RESULTS / "confirm").glob("manifest_check_*.csv")), *sorted((RESULTS / "confirm").glob("*check_*.json")),
                  *sorted((RESULTS / "stage4").glob("confirmdata_check_*.json"))]:
            shutil.copy2(f, out / f.name)
        if (TREES / "datasets").is_dir():
            shutil.copytree(TREES / "datasets", out / "datasets", dirs_exist_ok=True)

    tmp = None
    if a.reference is not None:
        ref, source = a.reference.resolve(), str(a.reference)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="arlrx2_ref_"))
        source = reference_from_git(tmp)
        ref = tmp
    if source is None or not all((ref / f).exists() for f in NEEDED):
        msg = ("No reference results are available yet. The folder is complete: send it to the corresponding author, "
               "who compares it with: python tools/s5_90_compare_rerun.py --rerun results/coauthor_reruns/<name>")
        (out / "comparison.md").write_text(f"# Re-run against the reference machine\n\n{msg}\n", encoding="utf-8", newline="\n")
        print(msg)
        return 0
    summary, table = compare(dst, ref)
    write_comparison(out, summary, table, source)
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path, help="record folder of a re-run on this machine (results/rerun_<name>)")
    g.add_argument("--rerun", type=Path, help="record folder received from a co-author (comparison only)")
    ap.add_argument("--reference", type=Path, help="analysis folder of the reference machine")
    ap.add_argument("--source", type=Path, help="dummy archives (code tests only, with --out)")
    ap.add_argument("--trees", type=Path, help="code tests only")
    ap.add_argument("--deep", type=Path, help="code tests only")
    ap.add_argument("--n-boot", type=int, default=CE.N_BOOT, help="code tests only")
    a = ap.parse_args()
    if a.source is None and (a.trees or a.deep or a.n_boot != CE.N_BOOT):
        print("--trees, --deep and --n-boot are only for code tests (--source)")
        return 1
    if a.out is not None:
        return rerun_side(a)
    rerun = a.rerun.resolve()
    folder = rerun / "analysis" if (rerun / "analysis" / "decision.json").exists() else rerun
    ref = (a.reference or OFFICIAL).resolve()
    missing = [str(p / f) for p in (folder, ref) for f in NEEDED if not (p / f).exists()]
    if missing:
        print("stopped: files missing: " + ", ".join(missing))
        return 1
    summary, table = compare(folder, ref)
    write_comparison(rerun, summary, table, str(a.reference or "results/confirm/analysis"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
