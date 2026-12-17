"""Stage 1: download the confirmation datasets (decision D2) and hash them, without
unpacking or opening them.

Usage (on the reference machine, from the repository root)
    python tools/s1_fetch_confirm.py --dataset all          # or dff | irpd | spr
    python tools/s1_fetch_confirm.py --dataset spr --dry-run

For each file the script streams the download to data/confirm/<code>/<name>.part while
computing its SHA-256, then
- if a published SHA-256 exists (Mendeley file records, docs/data_sources.md) and differs,
  the file is kept as <name>.rejected and the script stops with exit code 1;
- otherwise it is renamed to <name>.
A file already present is not downloaded again; its hash is checked instead.
When all files of a dataset are present, data/manifests/confirm_<code>.sha256 is written
(or checked, if it exists) and one row per file is appended to
results/stage1/download_log.csv (URL, time, bytes, SHA-256, expected, status).

Nothing is unpacked, parsed or loaded (data/confirm/README.md, rules 1 and 2), so the
confirmation-data guard is not needed here.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import platform
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arlrx2.paths import CONFIRM, MANIFESTS, RESULTS  # noqa: E402

KILTS = "https://www.chicagobooth.edu/research/kilts/research-data/-/media/enterprise/centers/kilts/datasets/dominicks-dataset"
MENDELEY = "https://data.mendeley.com/public-files/datasets"

# code -> list of (local name, URL, published SHA-256 or None, published size or None)
# Sources, licences and checksums: docs/data_sources.md (checked 2026-12-14).
FILES = {
    "dff": [
        ("wana_csv.zip", f"{KILTS}/movement_csv-files/wana_csv.zip", None, 31702949),
        ("upcana.csv", f"{KILTS}/upc_csv-files/upcana.csv", None, 32780),  # served gzip-encoded: 10,963 bytes on the wire (D2a)
        ("demo_stata.zip",
         "https://www.chicagobooth.edu/boothsitecore/docs/dff/store-demos-customer-count/demo_stata.zip",
         None, 168854),
        ("dominicks_manual_and_codebook.pdf",
         f"{KILTS}/dominicks-manual-and-codebook_kiltscenter.pdf", None, 10182109),
    ],
    "irpd": [
        # Mendeley file name: "IRPD Indonesian Retail Pharmacy Sales and Stock Transaction
        # Dataset (2023-2025).zip", version 3, doi:10.17632/w6zjtdjk9m.3
        ("irpd_v3.zip",
         f"{MENDELEY}/w6zjtdjk9m/files/a57a5a71-9e7c-4cb3-972a-9ca8366fddec/file_downloaded",
         "b7c5b872746dadc37bb80fb03351e568449bb187cb809360442a02252da9d350", 85620671),
    ],
    "spr": [
        # doi:10.17632/48xv8626yv.1
        ("data.zip",
         f"{MENDELEY}/48xv8626yv/files/d46a517c-5665-469c-b4ca-048b798e0255/file_downloaded",
         "7c14942a4412749737acfebeb117e0df4f8fa284aa49238eaa37e115e01e10d3", 16168353),
        ("README.txt",
         f"{MENDELEY}/48xv8626yv/files/6ad653d1-ff68-4e6a-a800-b9ae5853d65b/file_downloaded",
         "05767757bdb0387eb1ac90113ec1bd619ef50040d6544820084d8d12b9e4f6d0", 3312),
    ],
}
CHUNK = 1024 * 1024
LOG = RESULTS / "stage1" / "download_log.csv"
FIELDS = ["time", "platform", "dataset", "file", "url", "bytes", "sha256",
          "sha256_published", "size_published", "status"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, target: Path) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "arlrx-v2 research download"})
    h, n = hashlib.sha256(), 0
    with urllib.request.urlopen(req, timeout=120) as r, target.open("wb") as f:
        for block in iter(lambda: r.read(CHUNK), b""):
            f.write(block)
            h.update(block)
            n += len(block)
    return n, h.hexdigest()


def log(rows: list[dict]) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def fetch(code: str, dry: bool) -> bool:
    folder = CONFIRM / code
    folder.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    rows, ok = [], True
    for name, url, want, size in FILES[code]:
        final = folder / name
        if dry:
            print(f"would fetch {code}/{name} ({size:,} bytes) from {url}")
            continue
        if final.exists():
            n, got = final.stat().st_size, sha256_file(final)
            status = "present"
        else:
            part = folder / (name + ".part")
            print(f"downloading {code}/{name} ...", flush=True)
            n, got = download(url, part)
            status = "downloaded"
            if want and got != want:
                part.replace(folder / (name + ".rejected"))
                status = "REJECTED"
            else:
                part.replace(final)
        if want and got != want:
            status, ok = ("REJECTED" if status == "REJECTED" else "DIFF"), False
        rows.append(dict(time=stamp, platform=platform.platform(), dataset=code, file=name,
                         url=url, bytes=n, sha256=got, sha256_published=want or "",
                         size_published=size or "", status=status))
        print(f"{status:10s} {code}/{name} {n:,} bytes sha256 {got[:12]}...", flush=True)
    if dry:
        return True
    log(rows)
    if not ok:
        print(f"{code}: checksum failure; nothing written to the manifest", file=sys.stderr)
        return False
    lines = [f"{r['sha256']}  {r['file']}" for r in sorted(rows, key=lambda r: r["file"])]
    text = "\n".join(lines) + "\n"
    man = MANIFESTS / f"confirm_{code}.sha256"
    if man.exists():
        if man.read_text(encoding="utf-8") != text:
            print(f"{man} exists and differs from the files on disk", file=sys.stderr)
            return False
        print(f"{man.name}: matches")
    else:
        man.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {man}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=[*FILES, "all"])
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    a = ap.parse_args()
    codes = list(FILES) if a.dataset == "all" else [a.dataset]
    return 0 if all(fetch(c, a.dry_run) for c in codes) else 1


if __name__ == "__main__":
    sys.exit(main())
