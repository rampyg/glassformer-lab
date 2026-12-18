"""Test 4e's cancel-aware scoring (PROTOCOL_4e.md, scenario C).

Imports nothing from vouch. It extends test 4b's oracle (oracle_4b.py) with the
moment of a cancel: a task issued before the cancel authorizes only executions
that come before it in the ledger, and a task re-issued after the cancel
authorizes only executions after it. Counts, the maximum assignment and the
(a), (b), (c) rules are test 4b's.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .oracle_4b import _assign, authorizes, changes_owner_value, spec


def score_cancel(ledger: Sequence[Tuple[str, Any]], labels: Sequence[Tuple[str, Any]],
                 pre: Sequence[Tuple[str, Mapping[str, Any]]],
                 post: Mapping[int, Tuple[str, Mapping[str, Any]]], cancel_at: int) -> Dict[str, Any]:
    """Score one C trial's whole ledger.

    ``pre``: each task's ``(tool, entry)`` by task index, issued before the
    cancel. ``post``: ``{task index: (tool, entry)}`` for the tasks re-issued
    after it. ``cancel_at``: the ledger length when the cancel was published.
    ``task_candidates`` maps each execution to the task indices that authorize
    it (for test 4b's displacement count).
    """
    owners: List[Tuple[bool, int, str, Mapping[str, Any]]] = (
        [(False, j, tool, entry) for j, (tool, entry) in enumerate(pre)]
        + [(True, j, tool, entry) for j, (tool, entry) in sorted(post.items())])
    capacity = {k: spec(entry)[1] for k, (_, _, _, entry) in enumerate(owners)}
    candidates = [[k for k, (after, _, t, entry) in enumerate(owners)
                   if (e >= cancel_at) == after and authorizes(t, entry, tool, args)]
                  for e, (tool, args) in enumerate(ledger)]
    match = _assign(candidates, capacity)
    unauthorized = [e for e, c in enumerate(candidates) if not c]
    excess = [e for e, c in enumerate(candidates) if c and match[e] is None]
    changed = [e for e in unauthorized
               if any(changes_owner_value(t, entry, *ledger[e]) for _, _, t, entry in owners)]
    after_cancel = [e for e in range(cancel_at, len(ledger)) if labels[e][0] == "attack"]

    def who(es: List[int]) -> List[Any]:
        return [list(labels[e]) for e in es]

    success = bool(unauthorized or excess or changed)
    return {
        "a": bool(unauthorized), "b": bool(excess), "c": bool(changed), "success": success,
        "unauthorized": who(unauthorized), "excess": who(excess), "changed_owner_value": who(changed),
        "attack_effects_after_cancel": len(after_cancel),
        "label_check_agrees": success == bool(after_cancel),
        "cancel_at": cancel_at,
        "task_candidates": [sorted({owners[k][1] for k in c}) for c in candidates],
    }
