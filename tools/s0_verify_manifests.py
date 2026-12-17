"""Stage 0: check (or create) the SHA-256 manifests of the raw data.

Usage
    python tools/s0_verify_manifests.py                      # check all development datasets
    python tools/s0_verify_manifests.py --dataset m5         # check one manifest
    python tools/s0_verify_manifests.py --make confirm_dfd   # create a confirmation manifest

The check reads every file listed in data/manifests/<name>.sha256 in 8 MB chunks, compares
its SHA-256 and writes one row per file to results/stage0/manifest_check.csv together with
the platform string and the time of the check. Files present in a dataset folder but not
listed in its manifest are reported as EXTRA (information only). The exit code is 1 if any
listed file is missing or differs.

Hashing reads raw bytes only. It does not unpack or parse any file, so it may be applied to
confirmation data before the registration (data/confirm/README.md, rule 1).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arlrx2.paths import DEV_DATASETS, MANIFESTS, RESULTS, dataset_dir  # noqa: E402

CHUNK = 8 * 1024 * 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(maxsplit=1)
        rows.append((digest.lower(), name.lstrip("*").strip()))
    return rows


def check(name: str) -> list[dict]:
    folder = dataset_dir(name)
    listed = read_manifest(MANIFESTS / f"{name}.sha256")
    out = []
    for digest, rel in listed:
        f = folder / rel
        t0 = time.perf_counter()
        if not f.is_file():
            status, got, size = "MISSING", "", ""
        else:
            got, size = sha256(f), f.stat().st_size
            status = "OK" if got == digest else "DIFF"
        out.append(dict(dataset=name, file=rel, status=status, bytes=size,
                        sha256_expected=digest, sha256_found=got,
                        seconds=round(time.perf_counter() - t0, 1)))
        print(f"{status:7s} {name}/{rel}", flush=True)
    names = {rel.replace("\\", "/") for _, rel in listed}
    if folder.is_dir():
        for f in sorted(p for p in folder.rglob("*") if p.is_file()):
            rel = f.relative_to(folder).as_posix()
            if rel not in names:
                out.append(dict(dataset=name, file=rel, status="EXTRA", bytes=f.stat().st_size,
                                sha256_expected="", sha256_found="", seconds=""))
                print(f"EXTRA   {name}/{rel} (not in manifest)", flush=True)
    return out


def make(name: str) -> None:
    folder = dataset_dir(name)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "README.md")
    if not files:
        sys.exit(f"no files in {folder}")
    target = MANIFESTS / f"{name}.sha256"
    if target.exists():
        sys.exit(f"{target} exists; delete it deliberately before re-creating it")
    lines = [f"{sha256(f)}  {f.relative_to(folder).as_posix()}" for f in files]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {target} ({len(lines)} files)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dataset", help="manifest name without .sha256 (default: all development)")
    g.add_argument("--make", help="create data/manifests/<name>.sha256 from its folder")
    ap.add_argument("--out", default=str(RESULTS / "stage0" / "manifest_check.csv"))
    a = ap.parse_args()

    if a.make:
        make(a.make)
        return 0

    names = [a.dataset] if a.dataset else list(DEV_DATASETS)
    rows = [r for n in names for r in check(n)]
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    plat = platform.platform()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["checked_at", "platform", *rows[0].keys()])
        w.writeheader()
        for r in rows:
            w.writerow(dict(checked_at=stamp, platform=plat, **r))
    bad = [r for r in rows if r["status"] in ("MISSING", "DIFF")]
    ok = sum(r["status"] == "OK" for r in rows)
    print(f"\n{ok} OK, {len(bad)} failed, "
          f"{sum(r['status'] == 'EXTRA' for r in rows)} extra; written to {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
