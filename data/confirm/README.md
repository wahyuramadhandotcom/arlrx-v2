# Confirmation data (not tracked)

This folder holds the confirmation datasets chosen in decision D2 (`docs/decision_log.md`).

Rules until the tag `prereg-v2` exists and the pre-registration is archived:

1. Files are downloaded **unmodified** with `python tools/s1_fetch_confirm.py --dataset <code>`,
   which hashes them while downloading, rejects a file whose SHA-256 differs from the
   published one, writes `data/manifests/confirm_<code>.sha256` and logs every file in
   `results/stage1/download_log.csv` (hashing reads bytes only).
2. Files are **not** unpacked, opened, summarised, plotted or loaded by any script.
   Every loader in `src/arlrx2/` calls `guard.assert_confirmation_unlocked()` first.
3. Nothing in this folder is committed (see `.gitignore`); only the manifest
   `data/manifests/confirm_<name>.sha256` is tracked.
