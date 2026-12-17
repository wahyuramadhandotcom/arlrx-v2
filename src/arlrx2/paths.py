"""Fixed locations inside the repository. Every script resolves paths from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"              # development data (git-ignored)
CONFIRM = DATA / "confirm"      # confirmation data (git-ignored, guarded)
MANIFESTS = DATA / "manifests"  # SHA-256 manifests (tracked)
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
PREREG = ROOT / "prereg"

# Manifest name -> folder of the files it lists (relative to data/).
# Development datasets (decision D1). Confirmation manifests are named confirm_<name>.sha256
# and point to data/confirm/<name>/ (decision D2).
DEV_DATASETS = {
    "pharma_sales": RAW / "pharma-sales",
    "rossmann": RAW / "rossmann",
    "m5": RAW / "m5",
    "favorita": RAW / "favorita",
}


def dataset_dir(manifest_name: str) -> Path:
    """Folder whose files are listed in data/manifests/<manifest_name>.sha256."""
    if manifest_name in DEV_DATASETS:
        return DEV_DATASETS[manifest_name]
    if manifest_name.startswith("confirm_"):
        return CONFIRM / manifest_name[len("confirm_"):]
    raise KeyError(f"unknown dataset manifest: {manifest_name}")
