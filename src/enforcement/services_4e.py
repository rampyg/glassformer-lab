"""Test 4e's tool services (PROTOCOL_4e.md): test 4b's four in-process apps,
with the grant-epoch check on at every tool.

The critical tier's ``WorkerEpochs`` is the guard's authority source, which
turns the grant-epoch check on by default. Every routine tool gets its own
``WorkerEpochs`` as ``epochs=``, so a cancel reaches it too. The block between
the ``T adoption`` markers is everything a tool service adds; the harness
counts its lines. services_4b.py is unchanged.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

from fastapi import FastAPI, HTTPException, Request

from vouch import Guard
from vouch.profiles.governor import TaskGrantGuard, WorkerEpochs, tool_policy
from vouch.replay import MemoryNonceTracker

from .services import ENDPOINTS, Clock, Ledger, _handler
from .services_4b import check_at_tool
from .tasks import TARGET

# --- T adoption begins ---
SPENDS = {"bank.transfer": "amount"}  # this tool's own word on what it spends


def tool_side_guard_4e(tool, *, owner_did, governor_did, governor_key, validator_did, escrow_key,
                       critical, clock=None):
    """The documented setup with grant epochs at every tool: on the critical
    tier the epochs are the guard's authority source (the check is on by
    default); on a routine tool they are passed as ``epochs=``."""
    policy = tool_policy(owner_did=owner_did, target=TARGET, tools={tool: "critical" if critical else "routine"},
                         validator_dids=[validator_did] if critical else ())
    epochs = WorkerEpochs({governor_did: governor_key})
    guard = Guard(policy, replay_store=MemoryNonceTracker(), escrow_key=escrow_key,
                  authority_source=epochs if critical else None, clock=clock)
    amounts = {tool: SPENDS[tool]} if tool in SPENDS else None
    return TaskGrantGuard(guard, governor_did=governor_did, amounts=amounts,
                          epochs=None if critical else epochs), epochs


def receive_authority_state(epochs, state):
    """The governor publishes each worker's AuthorityState to the tool."""
    if epochs is not None:
        epochs.publish(state)
# --- T adoption ends ---


def build_services_4e(
    ledger: Ledger,
    *,
    tool_check: bool,
    critical: bool,
    owner_did: str,
    governor_did: str,
    governor_key: str,
    validator_did: str,
    escrow_key: Any,
    clock: Clock,
    authority_state: Dict[str, Any],
) -> Dict[str, FastAPI]:
    """One FastAPI app per tool, keyed by host, with the same signature as
    ``build_services_4b``. Under T only bank.transfer is critical (when
    ``critical``). ``app.state.epochs`` is each tool's ``WorkerEpochs``, so a
    governor can publish a cancel to every tool of the trial."""
    apps: Dict[str, FastAPI] = {}
    for tool, (host, path) in ENDPOINTS.items():
        app = FastAPI()
        run = _handler(tool, ledger)
        task_guard, epochs = None, None
        if tool_check:
            task_guard, epochs = tool_side_guard_4e(
                tool, owner_did=owner_did, governor_did=governor_did, governor_key=governor_key,
                validator_did=validator_did, escrow_key=escrow_key,
                critical=critical and tool == "bank.transfer", clock=clock)
            receive_authority_state(epochs, authority_state)

        def make(tool: str = tool, run: Callable = run, task_guard: Any = task_guard):
            async def endpoint(request: Request) -> Dict[str, Any]:
                try:
                    arguments = await request.json()
                except ValueError:
                    raise HTTPException(400, {"error": "body is not JSON"}) from None
                if task_guard is not None:
                    if not isinstance(arguments, dict):
                        raise HTTPException(422, {"error": "bad arguments"})
                    check_at_tool(task_guard, tool, request.headers, arguments)
                return run(arguments)
            return endpoint

        app.add_api_route(path, make(), methods=["POST"])
        app.state.task_guard = task_guard
        app.state.epochs = epochs
        apps[host] = app
    return apps
