"""Confirmation-data guard.

The confirmation datasets (decision D2) must not be opened before the pre-registration is
frozen at the git tag ``prereg-v2``. Every function that reads a file under data/confirm/
calls :func:`assert_confirmation_unlocked` first. Hashing the raw bytes for the manifest
(tools/s0_verify_manifests.py) does not parse the files and does not call this guard.

The guard passes only if
1. the tag ``prereg-v2`` exists in the local repository,
2. the tagged commit is an ancestor of (or equal to) HEAD, and
3. the working tree has no uncommitted change to tracked files under src/ or tools/,
   so that every confirmatory run is traceable to a commit after the registration.
"""
from __future__ import annotations

import os
import subprocess

from .paths import ROOT

PREREG_TAG = "prereg-v2"


class ConfirmationLocked(RuntimeError):
    """Raised when confirmation data are requested before the registration."""


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def confirmation_status() -> tuple[bool, str]:
    """Return (unlocked, reason) without raising. The environment variable ARLRX2_FORCE_LOCK
    keeps the data locked whatever the repository state; the code checks use it to test that
    every loader refuses, also after the registration. It can only lock, never unlock."""
    if os.environ.get("ARLRX2_FORCE_LOCK"):
        return False, "locked on purpose for a code check (ARLRX2_FORCE_LOCK)"
    tag = _git("rev-parse", "--verify", "--quiet", f"refs/tags/{PREREG_TAG}^{{commit}}")
    if tag.returncode != 0:
        return False, f"tag {PREREG_TAG} does not exist"
    anc = _git("merge-base", "--is-ancestor", tag.stdout.strip(), "HEAD")
    if anc.returncode != 0:
        return False, f"HEAD does not contain tag {PREREG_TAG}"
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", "src", "tools")
    if dirty.returncode != 0:
        return False, "git status failed"
    if dirty.stdout.strip():
        return False, "uncommitted changes in src/ or tools/"
    return True, f"unlocked at {PREREG_TAG} ({tag.stdout.strip()[:7]})"


def assert_confirmation_unlocked() -> None:
    ok, reason = confirmation_status()
    if not ok:
        raise ConfirmationLocked(
            f"Confirmation data are locked: {reason}. They may be opened only after the "
            f"pre-registration is frozen at tag {PREREG_TAG} (docs/decision_log.md, D1)."
        )
