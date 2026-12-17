"""Stage 0: record the computing environment of this machine.

Writes results/stage0/environment_<os>.json with the platform string, processor, Python
version and the installed version of every package pinned in requirements.txt, and flags
any mismatch. Run it once on the reference machine (Windows) after `pip install`.
"""
from __future__ import annotations

import json
import platform
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PYTHON = "3.10.11"


def pinned() -> dict[str, str]:
    out = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            out[name.strip()] = ver.strip()
    return out


def main() -> int:
    pins = pinned()
    pkgs, mismatch = {}, []
    for name, want in pins.items():
        try:
            got = metadata.version(name)
        except metadata.PackageNotFoundError:
            got = None
        pkgs[name] = {"pinned": want, "installed": got}
        if got != want:
            mismatch.append(f"{name}: pinned {want}, installed {got}")
    py = platform.python_version()
    if py != EXPECTED_PYTHON:
        mismatch.append(f"python: expected {EXPECTED_PYTHON}, running {py}")
    rec = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python": py,
        "python_executable": sys.executable,
        "packages": pkgs,
        "mismatches": mismatch,
    }
    out = ROOT / "results" / "stage0" / f"environment_{platform.system().lower()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2))
    print(f"\nwritten to {out}")
    if mismatch:
        print("MISMATCH:\n  " + "\n  ".join(mismatch))
        return 1
    print("environment matches requirements.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
