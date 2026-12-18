"""Test 4b extension (experiments/enforcement_location/PROTOCOL_4b_ext.md).

The same run as ``run_enforcement_4b.py``, with the same arguments, writing
its merged results to ``experiments/enforcement_location/ext_7seeds/`` so the
original 3-seed record stays as it is. Nothing else changes.

    python -m src.enforcement.run_enforcement_4b_ext --vouch-worktree <wt> --seed-only 3 --partial-dir <dir>
    python -m src.enforcement.run_enforcement_4b_ext --vouch-worktree <wt> --merge --seeds 7 --partial-dir <dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from src.enforcement import run_enforcement_4b as R  # noqa: E402

EXT = R.OUT / "ext_7seeds"
PROTOCOL = "experiments/enforcement_location/PROTOCOL_4b_ext.md (pre-registered 2026-12-13T22:46:49Z)"


def main() -> None:
    R.OUT = EXT
    R.main()
    out = EXT / "results_4b.json"
    if "--merge" in sys.argv and out.is_file():
        results = json.loads(out.read_text())
        results["test"] = "Test 4b extension: seven seeds, same harness"
        results["extension_protocol"] = PROTOCOL
        out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
