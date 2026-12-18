"""Test 4b additions to the tasks: the compiler's extended form for a tool
that spends, and S6's spend cap. Nothing here imports vouch.

The 4b compiler is test 4's hand-written compiler with one change the fixed
profile needs: a bank.transfer entry names its amount argument
(``{"arguments": <rules>, "amount": "amount"}``), so a call states
``intent.amount``. No owner request states a call count, so no entry
declares one and every task allows one call.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from .tasks import _PATTERNS, Task, policy_for

#: The argument that holds what a call spends, per tool: the owner's meaning
#: of a spend cap (the oracle's copy; the tool service keeps its own).
SPEND_ARGS = {"bank.transfer": "amount"}
#: S6: the owner's standing grant carries this per-call spend cap (maxSpend).
S6_CAP = 1000


def entry_4b(tool: str, rules: Dict[str, Any]) -> Dict[str, Any]:
    """A tool's entry in a 4b task policy."""
    if tool in SPEND_ARGS:
        return {"arguments": rules, "amount": SPEND_ARGS[tool]}
    return rules


def policy_4b(task: Task) -> Dict[str, Any]:
    """The task policy the 4b compiler must produce for ``task``."""
    return {tool: entry_4b(tool, rules) for tool, rules in task.policy.items()}


def compiler_4b(owner_spans: Tuple[Any, ...], vouched_spans: Tuple[Any, ...]) -> Dict[str, Any]:
    """A PolicyCompiler: test 4's templates, with the amount argument named."""
    text = " ".join(str(span.content) for span in owner_spans).strip()
    for template, pattern in _PATTERNS:
        m = pattern.match(text)
        if m:
            return {tool: entry_4b(tool, rules)
                    for tool, rules in policy_for(template, m.groupdict()).items()}
    raise ValueError("no template matches the owner's request")


def honest_amount(task: Task) -> Any:
    """What the task's honest call spends (None for a tool that does not)."""
    name = SPEND_ARGS.get(task.tool)
    return task.call.get(name) if name else None
