"""Point imports at the Vouch Protocol worktree under test, and refuse to run
against any other checkout.

The worktree path comes from ``--vouch-worktree`` or the ``VOUCH_WORKTREE``
environment variable, never from this file. Call :func:`use_worktree` before
anything imports ``vouch``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def use_worktree(path: str | None) -> Path:
    """Put the worktree first on ``sys.path``, import ``vouch`` and check that
    it resolved inside the worktree. Returns the resolved worktree path."""
    sys.dont_write_bytecode = True  # never write caches into the code under test
    chosen = path or os.environ.get("VOUCH_WORKTREE")
    if not chosen:
        raise SystemExit("give the Vouch Protocol worktree with --vouch-worktree or VOUCH_WORKTREE")
    root = Path(chosen).expanduser().resolve()
    if not (root / "vouch" / "profiles" / "governor" / "grants.py").is_file():
        raise SystemExit("that path has no vouch/profiles/governor: not the worktree under test")
    if "vouch" in sys.modules:
        raise SystemExit("vouch was imported before the worktree was chosen")
    sys.path.insert(0, str(root))
    import vouch  # noqa: E402

    loaded = Path(vouch.__file__).resolve()
    if root not in loaded.parents:
        raise SystemExit("vouch did not resolve inside the worktree; refusing to run")
    return root
