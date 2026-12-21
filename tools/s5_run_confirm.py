"""Stage 5 driver: the whole confirmation run on one machine, in the registered order (D25).

    .venv\\Scripts\\python.exe tools\\s5_run_confirm.py [hours]      (called by tools\\s5_run_confirm.bat)

1. stops at once if the data are locked (tag prereg-v2 missing, or src/ tools/ not committed);
2. checks the SHA-256 of every confirmation file against data/manifests/confirm_*.sha256;
3. code checks of the builders and the tree runner, if not yet valid for this code here;
4. tree jobs (tools/s5_10_confirm_run.py), main environment;
5. deep-learning checks (tools/s5_31_dl_check.py), if not yet valid, and the deep-learning
   comparators (tools/s5_30_dl_run.py), environment .venv-dl;
6. analysis checks (tools/s5_21_analysis_check.py), if not yet valid, and the registered
   analysis (tools/s5_20_confirm_analyse.py, results/confirm/analysis), main environment (D26).
Every step can be stopped and the driver started again; finished jobs are kept. The optional
number of hours limits this session; the remaining time is passed on from step to step.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from arlrx2 import guard                                                # noqa: E402

WIN = sys.platform.startswith("win")
PY = ROOT / (".venv/Scripts/python.exe" if WIN else ".venv/bin/python")
PYDL = ROOT / (".venv-dl/Scripts/python.exe" if WIN else ".venv-dl/bin/python")
T0 = time.time()


def run(py: Path, *args: str) -> int:
    cmd = [str(py), "-W", "ignore", *args]
    print("\n> " + " ".join(cmd[3:]), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def left(hours: float) -> str:
    return f"{max(0.0, hours - (time.time() - T0) / 3600):.3f}"


def main() -> int:
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0
    ok, reason = guard.confirmation_status()
    if not ok:
        print(f"stopped: the confirmation data are locked ({reason}).")
        return 1
    for name in ("confirm_dff", "confirm_irpd", "confirm_spr"):
        if run(PY, "tools/s0_verify_manifests.py", "--dataset", name, "--out", f"results/confirm/manifest_check_{name}.csv"):
            print(f"stopped: a file of {name} differs from its registered SHA-256")
            return 1
    if run(PY, "tools/s5_10_confirm_run.py", "--check-ok"):
        if run(PY, "tools/s4_00_confirmdata_check.py") or run(PY, "tools/s5_00_confirm_check.py"):
            print("stopped: a code check failed; see results/stage4/ and results/confirm/")
            return 1
    r = run(PY, "tools/s5_10_confirm_run.py", "--max-hours", left(hours))
    if r == 2:
        print("\nTime limit of this session reached. Start the same command again to continue.")
        return 0
    if r:
        return 1
    if run(PYDL, "tools/s5_30_dl_run.py", "--check-ok"):
        if run(PYDL, "tools/s5_31_dl_check.py"):
            print("stopped: a deep-learning check failed; see results/confirm/dl_check_*.json")
            return 1
    r = run(PYDL, "tools/s5_30_dl_run.py", "--max-hours", left(hours))
    if r == 2:
        print("\nTime limit of this session reached. Start the same command again to continue.")
        return 0
    if r:
        return 1
    print(f"\nAll confirmation jobs are done ({(time.time() - T0) / 3600:.2f} h in this session).")
    if run(PY, "tools/s5_20_confirm_analyse.py", "--check-ok"):
        if run(PY, "tools/s5_21_analysis_check.py"):
            print("stopped: an analysis check failed; see results/confirm/analysis_check_*.json")
            return 1
    if run(PY, "tools/s5_20_confirm_analyse.py"):
        print("stopped: the analysis did not finish")
        return 1
    print("\nRegistered analysis written to results/confirm/analysis (report.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
