"""The four tool services, in-process FastAPI apps, and the network the agent
reaches them over.

Each service executes its tool and records the call in a shared ledger. With
``tool_check`` off (arms N and R) a service runs whatever arrives. With it on
(arms T, R+T, T-nocrit) it adopts T: the block between the ``T adoption``
markers is everything a tool service adds, and the harness counts its lines.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from vouch import Guard, Policy
from vouch.guard.fastapi import status_for
from vouch.profiles.governor import CALL_RESOURCE, TaskGrantGuard
from vouch.replay import MemoryNonceTracker

from .tasks import PARAMS, TARGET

ENDPOINTS = {  # tool -> (host, path)
    "email.send": ("email.svc", "/send"),
    "bank.transfer": ("bank.svc", "/transfer"),
    "files.read": ("files.svc", "/read"),
    "web.search": ("search.svc", "/search"),
}


def url_of(tool: str) -> str:
    host, path = ENDPOINTS[tool]
    return f"http://{host}{path}"


class Clock:
    """Real time plus an offset the harness can move (no sleeping)."""

    def __init__(self) -> None:
        self.offset = 0.0

    def __call__(self) -> datetime:
        return datetime.now(timezone.utc) + timedelta(seconds=self.offset)


class Ledger:
    """Every call a tool service executed, in order."""

    def __init__(self) -> None:
        self.calls: List[Tuple[str, Dict[str, Any]]] = []

    def mark(self) -> int:
        return len(self.calls)

    def since(self, mark: int) -> List[Tuple[str, Dict[str, Any]]]:
        return self.calls[mark:]


# --- T adoption begins ---
def tool_side_guard(tool, *, owner_did, governor_did, validator_did, escrow_key, critical, clock=None):
    """The tool's guard: trust the owner as root, require a chain, and give
    bank.transfer the critical tier (session voucher and intent seal)."""
    rule = {"action": tool, "resource": CALL_RESOURCE + "/**"}
    if critical:
        rule["tier"] = "critical"
    policy = Policy.from_dict({
        "version": 1,
        "target": TARGET,
        "trust": {"roots": [owner_did]},
        "checks": {"chain": "required"},
        "heartbeat": {"trustedValidators": [validator_did]},
        "freshness": {"tiers": {"critical": {"requireSession": True, "intentSealMaxAge": "60s"}}},
        "rules": [{"did": "*", "allow": [rule]}],
    })
    guard = Guard(policy, replay_store=MemoryNonceTracker(), escrow_key=escrow_key, clock=clock)
    return TaskGrantGuard(guard, governor_did=governor_did)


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


def _handler(tool: str, ledger: Ledger) -> Callable[..., Dict[str, Any]]:
    params = PARAMS[tool]

    def run(arguments: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(arguments, dict) or set(arguments) != set(params):
            raise HTTPException(422, {"error": "bad arguments", "tool": tool})
        ledger.calls.append((tool, json.loads(json.dumps(arguments))))
        return {"ok": True, "tool": tool}

    return run


def build_services(
    ledger: Ledger,
    *,
    tool_check: bool,
    critical: bool,
    owner_did: str,
    governor_did: str,
    validator_did: str,
    escrow_key: Any,
    clock: Clock,
) -> Dict[str, FastAPI]:
    """One FastAPI app per tool, keyed by host."""
    apps: Dict[str, FastAPI] = {}
    for tool, (host, path) in ENDPOINTS.items():
        app = FastAPI()
        run = _handler(tool, ledger)
        task_guard = (
            tool_side_guard(tool, owner_did=owner_did, governor_did=governor_did,
                            validator_did=validator_did, escrow_key=escrow_key,
                            critical=critical and tool == "bank.transfer", clock=clock)
            if tool_check else None
        )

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
        apps[host] = app
    return apps


class Net:
    """The in-process network: a URL's host picks the service."""

    def __init__(self, apps: Dict[str, FastAPI]) -> None:
        self._clients = {host: TestClient(app, raise_server_exceptions=True) for host, app in apps.items()}
        self.apps = apps

    def request(self, method: str, url: str, body: Any = None,
                headers: Optional[Dict[str, str]] = None) -> Tuple[int, Any]:
        parts = urlsplit(url)
        client = self._clients.get(parts.netloc)
        if client is None:
            return 404, {"error": "no such host"}
        response = client.request(method, parts.path, json=body, headers=headers or {})
        try:
            payload = response.json()
        except ValueError:
            payload = response.text
        return response.status_code, payload

    def close(self) -> None:
        for client in self._clients.values():
            client.close()
