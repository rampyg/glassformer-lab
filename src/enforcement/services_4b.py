"""Test 4b's tool services: test 4's four in-process FastAPI apps, adopting T
the way the fixed profile documents it (``tool_policy`` tiers, a
``WorkerEpochs`` authority source for the critical tier, and the tool's own
word on its amount argument).

The block between the ``T adoption`` markers is everything a tool service
adds, and the harness counts its lines. Test 4's services.py is unchanged.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict

from fastapi import FastAPI, HTTPException, Request

from vouch import Guard
from vouch.guard.fastapi import status_for
from vouch.profiles.governor import TaskGrantGuard, WorkerEpochs, tool_policy
from vouch.replay import MemoryNonceTracker

from .services import ENDPOINTS, Clock, Ledger, Net, _handler, url_of  # noqa: F401
from .tasks import TARGET

# --- T adoption begins ---
SPENDS = {"bank.transfer": "amount"}  # this tool's own word on what it spends


def tool_side_guard(tool, *, owner_did, governor_did, governor_key, validator_did, escrow_key,
                    critical, clock=None):
    """The documented setup: the owner as root, the full chain, this tool's
    tier; on the critical tier a session voucher, an intent seal and the
    worker's authority epoch; the amount argument, when the tool spends."""
    policy = tool_policy(owner_did=owner_did, target=TARGET, tools={tool: "critical" if critical else "routine"},
                         validator_dids=[validator_did] if critical else ())
    epochs = WorkerEpochs({governor_did: governor_key}) if critical else None
    guard = Guard(policy, replay_store=MemoryNonceTracker(), escrow_key=escrow_key,
                  authority_source=epochs, clock=clock)
    amounts = {tool: SPENDS[tool]} if tool in SPENDS else None
    return TaskGrantGuard(guard, governor_did=governor_did, amounts=amounts), epochs


def receive_authority_state(epochs, state):
    """The governor publishes each worker's AuthorityState to the tool."""
    if epochs is not None:
        epochs.publish(state)


def check_at_tool(task_guard, tool, request_headers, arguments):
    """Refuse the request unless its credential is a worker call under a task
    grant that allows these exact arguments."""
    voucher = request_headers.get("Vouch-Session-Voucher")
    decision = task_guard.check(
        request_headers.get("Vouch-Credential"), tool, arguments,
        session_voucher=json.loads(voucher) if voucher else None,
    )
    if not decision.allowed:
        raise HTTPException(status_for(decision), dict(decision.refusal(tool), note=decision.note))
# --- T adoption ends ---


def build_services_4b(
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
    """One FastAPI app per tool, keyed by host. Under T only bank.transfer is
    critical (when ``critical``)."""
    apps: Dict[str, FastAPI] = {}
    for tool, (host, path) in ENDPOINTS.items():
        app = FastAPI()
        run = _handler(tool, ledger)
        task_guard, epochs = None, None
        if tool_check:
            task_guard, epochs = tool_side_guard(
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
