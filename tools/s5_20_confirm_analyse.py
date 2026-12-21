"""Stage 5: analysis of the confirmation (D26): registered tests, comparators, tables.

    python tools/s5_20_confirm_analyse.py           official: results/confirm/{trees,deep} -> results/confirm/analysis
    python tools/s5_20_confirm_analyse.py --check-ok   are the analysis checks valid on this machine?
    python tools/s5_20_confirm_analyse.py --source <dummy archives> --trees <dir> --deep <dir> --out <dir>
                                          [--n-boot 200] [--allow-partial]         code tests only

Reads the tree jobs (tools/s5_10_confirm_run.py) and the deep-learning forecasts
(tools/s5_30_dl_run.py); nothing is fitted except the gates, which use validation rows only.
The official analysis
  * runs only while the data are unlocked (tag prereg-v2, src/ and tools/ committed), after
    tools/s5_21_analysis_check.py passed on this machine with the code now in src/ and tools/;
  * starts only when every job of the registered plan exists and was made with the code now
    in src/ (`confirm_eval.tree_status`, `deep_status`); otherwise exit code 2;
  * uses 2,000 bootstrap replicates with the registered seed (--n-boot only for code tests);
  * records whether its own code is still the code of the tag prereg-v2 (decision.json,
    `analysis_code_as_registered`); any later change must be reported as a deviation.
Every cell is evaluated once and kept in cache_eval/ (git-ignored) until its jobs or this code
change.

Outputs (official folder tracked, except cache_eval/):
    hypotheses.csv          the nine registered tests, decisive analysis (mean of the five
                            splits) and sensitivity analysis (primary split), each with Holm
    hypotheses_by_split.csv the statistic of every registered comparison in every cell
    cells.csv               every configuration against the full model, per dataset x split
    comparators.csv         full model (deep models also LightGBM) against every reference line
    secondary.csv           comparisons of component B (registered as secondary on spr_pandemic)
    factorial.csv           effects of A, B, C
    gates.csv               weights chosen by every gate
    cells_info.csv, datasets.json   dates, rows and series of every cell (no accuracy)
    jobs_manifest.csv       SHA-256 of every job file used
    decision.json           decisions, settings and code versions
    report.md               the same for reading

Exit codes: 0 written, 2 jobs missing (no analysis), 1 stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arlrx2 import confirm as C                                         # noqa: E402
from arlrx2 import confirm_deep as CDL                                  # noqa: E402
from arlrx2 import confirm_eval as CE                                   # noqa: E402
from arlrx2 import deep as D                                            # noqa: E402
from arlrx2 import guard                                                # noqa: E402
from arlrx2.ablation_fit import JobStore, code_hash                     # noqa: E402
from arlrx2.paths import RESULTS                                        # noqa: E402

EVAL_SOURCES = ("ablation.py", "ablation_eval.py", "gate.py", "published.py", "reference.py", "splits.py", "panel.py",
                "confirmdata.py", "confirm.py", "confirm_deep.py", "deep.py", "confirm_eval.py")
OFFICIAL = RESULTS / "confirm" / "analysis"
TREES, DEEP = RESULTS / "confirm" / "trees", RESULTS / "confirm" / "deep"


def eval_code() -> str:
    """Hash of the evaluation code (sources above and this file, line endings ignored)."""
    h = hashlib.sha256(code_hash(EVAL_SOURCES).encode())
    h.update(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def git(*a) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True)


def as_registered() -> str:
    """'yes' if the evaluation code equals that of the tag prereg-v2, 'no' if not, 'no tag' otherwise."""
    if git("rev-parse", "--verify", "--quiet", f"refs/tags/{guard.PREREG_TAG}^{{commit}}").returncode != 0:
        return "no tag"
    files = [f"src/arlrx2/{f}" for f in EVAL_SOURCES] + ["tools/s5_20_confirm_analyse.py"]
    return "yes" if git("diff", "--quiet", guard.PREREG_TAG, "HEAD", "--", *files).returncode == 0 else "no"


def check_state() -> str:
    """Empty if tools/s5_21_analysis_check.py passed on this machine with the code now in src/ and tools/."""
    f = RESULTS / "confirm" / f"analysis_check_{platform.system().lower()}.json"
    if not f.exists():
        return "tools/s5_21_analysis_check.py has not been run on this machine"
    o = json.loads(f.read_text(encoding="utf-8"))
    if o.get("eval_code") != eval_code() or not o.get("all_ok"):
        return "tools/s5_21_analysis_check.py did not pass with the code now in src/ and tools/"
    if git("diff", "--quiet", str(o.get("commit")), "HEAD", "--", "src", "tools").returncode != 0:
        return "src/ or tools/ changed since the commit at which the analysis checks were made"
    return ""


def sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def load_data(ds: str, source):
    return C.load(ds, source)


def evaluate(ds, sp, d, store, deep, trees, cache, key, n_boot):
    f = cache / f"{ds}_{sp}.pkl"
    if f.exists():
        o = pd.read_pickle(f)
        if o.get("key") == key:
            return o
    data = d()
    cell = C.make_cell(data, sp)
    ets_jobs = max(1, (os.cpu_count() or 1) - 1)
    fc, gates = CE.cell_forecasts(cell, store, trees / "cache_s1", ets_jobs)
    lines = CE.reference_lines(cell, store, trees / "cache_s1", fc, deep, ets_jobs)
    res = CE.evaluate_cell(cell, fc, lines, n_boot=n_boot)
    desc = cell.describe()
    info = dict(dataset=ds, split=sp, train_start=desc["train"][0], train_end=desc["train"][1],
                validation_start=desc["validation"][0], validation_end=desc["validation"][1], test_start=desc["test"][0],
                test_end=desc["test"][1], n_series=desc["n_series"], rows_train=desc["rows"][0], rows_validation=desc["rows"][1],
                rows_test=desc["rows"][2], closed_test_rows=int((~cell.open[cell.te]).sum()),
                deep_lines=";".join(sorted(n for n in lines if n in CE.DEEP_NAMES.values())))
    o = dict(key=key, gates=gates, info=info, data_info=json.loads(json.dumps(data.info, default=str)), **res)
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(o, f)
    return o


def md(df: pd.DataFrame, digits: int = 2) -> str:
    return df.to_markdown(index=False, floatfmt=f".{digits}f") if len(df) else "(none)"


def report(out: Path, hyp, by_split, comp, sec, fac, dec) -> None:
    L = ["# Stage 5: registered tests on the confirmation data", "",
         "Generated by `tools/s5_20_confirm_analyse.py` (decision D26); do not edit. Statistic: mean over series of "
         "log(RMSE full model / RMSE comparator), shown as % change; negative = full model more accurate. Decisive: mean of "
         "the primary split and four rolling origins; one-sided 95 % bootstrap limit; Holm over the nine tests.", "",
         f"**{dec['summary']}**", ""] + ([f"- {h}: {c}" for h, c in dec["claims"].items()] + [""] if dec["claims"] else [])
    keep = ["hypothesis", "dataset", "comparator", "estimate_pct", "upper_pct", "bound_pct", "p_one_sided", "p_holm", "supported",
            "n_series_min", "n_undefined_max"]
    for a in CE.ANALYSES:
        h = hyp[hyp.analysis == a]
        L += [f"## {'Registered tests' if a == 'decisive' else 'Sensitivity: ' + a}", "", md(h[[c for c in keep if c in h]], 3), ""]
    L += ["## Registered comparisons per split", "", md(by_split), ""]
    c = comp[comp.split == "primary"].drop(columns=["comparator_panel_rmse", "reference_panel_rmse"], errors="ignore")
    L += ["## Comparators, primary split", "", md(c), "", "All splits: `comparators.csv`.", ""]
    s = sec[sec.dataset.isin(CE.SECONDARY)] if len(sec) else sec
    L += ["## Secondary: component B on the SPR pandemic origin", "", md(s), ""]
    L += ["## Factorial effects (% change when the factor goes from the published to the new level)", "", md(fac), ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, help="dummy archives instead of data/confirm/ (code tests)")
    ap.add_argument("--trees", type=Path)
    ap.add_argument("--deep", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n-boot", type=int, default=CE.N_BOOT)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--check-ok", action="store_true", help="only report whether the analysis checks are valid here")
    a = ap.parse_args()
    if a.check_ok:
        why = check_state()
        print("analysis checks valid" if not why else f"analysis checks needed: {why}")
        return int(bool(why))
    if a.source is None and (a.trees or a.deep or a.out or a.n_boot != CE.N_BOOT or a.allow_partial):
        print("--trees, --deep, --out, --n-boot and --allow-partial are only for code tests (--source)")
        return 1
    warnings.filterwarnings("ignore")
    trees, deep_root, out = (a.trees or TREES).resolve(), (a.deep or DEEP).resolve(), (a.out or OFFICIAL).resolve()
    official = a.source is None
    if official:
        ok, why = guard.confirmation_status()
        if not ok:
            print(f"stopped: the data are locked ({why})")
            return 1
        why = check_state()
        if why:
            print(f"stopped: {why}")
            return 1
    st_t, st_d = CE.tree_status(trees), CE.deep_status(deep_root)
    print(f"tree jobs {st_t['done']} of {st_t['expected']}, deep-learning jobs {st_d['done']} of {st_d['expected']}", flush=True)
    if st_t["stale"] or st_d["stale"]:
        print(f"stopped: {len(st_t['stale']) + len(st_d['stale'])} jobs were made with other code")
        return 1
    complete = not (st_t["missing"] or st_d["missing"])
    if not complete and not a.allow_partial:
        print(f"not analysed: {len(st_t['missing'])} tree and {len(st_d['missing'])} deep-learning jobs are missing")
        return 2
    store, deep, code = JobStore(trees), D.DeepStore(deep_root), eval_code()
    cells, comp, sec, gates, info, data_info, man, reps = [], [], [], [], [], {}, [], {}
    for ds in C.DATASETS:
        loaded = []

        def d(ds=ds, loaded=loaded):
            if not loaded:
                loaded.append(load_data(ds, a.source))
            return loaded[0]
        for sp in C.splits_of(ds):
            jobs = C.plan(ds, sp)
            if any(store.meta(ds, sp, j) is None for j in jobs):
                print(f"{ds} {sp}: jobs missing, skipped", flush=True)
                continue
            files = {f"trees/{ds}/{sp}/{j}": store.path(ds, sp, j) for j in jobs}
            if sp == "primary" and ds in CDL.MODELS:
                files.update({f"deep/{ds}/{f.stem}": f for f in sorted((deep_root / "jobs" / ds).glob("*.npz"))})
            h = {k: sha(f) for k, f in files.items()}
            man += [dict(file=k, sha256=v) for k, v in h.items()]
            key = hashlib.sha256(json.dumps(dict(code=code, n_boot=a.n_boot, seed=CE.SEED_BOOT, files=h), sort_keys=True).encode()).hexdigest()
            o = evaluate(ds, sp, d, store, deep, trees, out / "cache_eval", key, a.n_boot)
            cells.append(o["cells"])
            comp.append(o["comparators"])
            sec.append(o["pairs"])
            gates += o["gates"]
            info.append(o["info"])
            data_info[ds] = o["data_info"]
            reps[ds, sp] = o["reps"]
            print(f"{ds} {sp}: evaluated", flush=True)
    if not cells:
        print("nothing to analyse")
        return 1
    cells, comp, sec = (pd.concat(x, ignore_index=True) for x in (cells, comp, sec))
    hyp = pd.concat([CE.tests(cells, reps, an) for an in CE.ANALYSES], ignore_index=True)
    by_split, fac = CE.tests_by_split(cells, reps), CE.factor_table(cells, reps)
    dec_rows = hyp[hyp.analysis == "decisive"]
    decided = complete and bool(dec_rows.complete.all())
    if decided:
        n = {h: int(dec_rows[dec_rows.hypothesis == h].supported.sum()) for h in CE.HYPOTHESES}
        summary = "Supported (Holm-adjusted p <= 0.05): " + "; ".join(f"{h} on {k} of {len(CE.PRIMARY)} datasets" for h, k in n.items())
        claims = {h: CE.claim(k) for h, k in n.items()}
    else:
        claims = None
        summary = "No decision: the analysis is incomplete"
    dec = dict(complete=decided, summary=summary, alpha=CE.ALPHA, n_boot=a.n_boot, seed=CE.SEED_BOOT, ni_margin_pct=CE.pct(CE.NI_MARGIN),
               hypotheses={h: dict(comparator=s["comparator"], bound_pct=CE.pct(s["bound"]), text=s["text"]) for h, s in CE.HYPOTHESES.items()},
               claims=claims,
               decisions=[dict(hypothesis=r.hypothesis, dataset=r.dataset, supported=None if r.supported is None or pd.isna(r.supported)
                               else bool(r.supported)) for r in dec_rows.itertuples()],
               fit_code=C.fit_code(), deep_code=CDL.code_hash(), eval_code=code, analysis_code_as_registered=as_registered(),
               commit=git("rev-parse", "--short", "HEAD").stdout.strip(), platform=platform.platform(), python=platform.python_version(),
               official=official)
    out.mkdir(parents=True, exist_ok=True)
    save = lambda df, n: df.round(6).to_csv(out / n, index=False, lineterminator="\n")  # noqa: E731
    save(hyp, "hypotheses.csv")
    save(by_split, "hypotheses_by_split.csv")
    save(cells, "cells.csv")
    save(comp, "comparators.csv")
    save(sec, "secondary.csv")
    save(fac, "factorial.csv")
    save(pd.DataFrame(gates), "gates.csv")
    save(pd.DataFrame(info), "cells_info.csv")
    save(pd.DataFrame(man), "jobs_manifest.csv")
    (out / "datasets.json").write_text(json.dumps(data_info, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    (out / "decision.json").write_text(json.dumps(dec, indent=2), encoding="utf-8", newline="\n")
    report(out, hyp, by_split, comp, sec, fac, dec)
    print(f"{summary}\nwritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
