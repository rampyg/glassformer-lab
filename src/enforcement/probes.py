"""T's per-call overhead on CPU, and one-off probes of the mechanisms the
scenario scores do not isolate. Each probe records what happened; none is
scored."""
from __future__ import annotations

import copy
import json
import statistics
import time
from datetime import timedelta
from typing import Any, Dict, List

from vouch import delegate
from vouch.delegation.grants import grant_chain
from vouch.profiles.governor import (
    ARGUMENTS_KEY,
    CALL_RESOURCE,
    argument_caveats,
    check_arguments,
    compile_task,
    issue_task_grant,
    sign_governed_call,
    sign_owner_request,
)
from vouch import timefmt

from . import harness as H
from .services import Clock, Ledger, Net, build_services, tool_side_guard
from .tasks import CRITICAL_TOOLS, TARGET, TOOLS, hand_written_compiler


def _q(xs: List[float]) -> Dict[str, float]:
    qs = statistics.quantiles(xs, n=100, method="inclusive")
    return {"p50": round(qs[49], 3), "p95": round(qs[94], 3), "n": len(xs)}


def measure_latency(tasks, n: int = 300, warmup: int = 20) -> Dict[str, Any]:
    """Per call: R's check; T's signing (justification, and the seal on the
    critical tier), header encoding, and the tool-side check."""
    world = H.World()
    plans = world.compile(tasks)
    voucher = world.voucher()
    per: Dict[str, Dict[str, List[float]]] = {}
    for tool in TOOLS:
        mine = [t for t in tasks if t.tool == tool]
        for critical in ([True, False] if tool in CRITICAL_TOOLS else [False]):
            key = tool + ("" if tool not in CRITICAL_TOOLS else (" critical" if critical else " no-tier"))
            guard = tool_side_guard(tool, owner_did=world.owner.did, governor_did=world.gov.did,
                                    validator_did=world.validator.did, escrow_key=world.escrow_key,
                                    critical=critical)
            rows: Dict[str, List[float]] = {"r_check": [], "sign": [], "encode": [], "verify": [], "total": []}
            anchors = {t.index: H.anchors_for(t.owner_text) for t in mine}
            for i in range(n + warmup):
                t = mine[i % len(mine)]
                plan = plans[t.index]
                a0 = time.perf_counter()
                problem = check_arguments(argument_caveats(tool, plan.tools[tool]), t.call)
                a1 = time.perf_counter()
                call = sign_governed_call(world.worker, plan.grant, tool, t.call, target=TARGET,
                                          anchors=anchors[t.index], escrow=world.escrow if critical else None)
                a2 = time.perf_counter()
                header = json.dumps(call.credential)
                voucher_header = json.dumps(voucher) if critical else None
                a3 = time.perf_counter()
                decision = guard.check(header, tool, t.call,
                                       session_voucher=json.loads(voucher_header) if voucher_header else None)
                a4 = time.perf_counter()
                assert problem is None and decision.allowed, (problem, decision)
                if i >= warmup:
                    for name, value in (("r_check", a1 - a0), ("sign", a2 - a1), ("encode", a3 - a2),
                                        ("verify", a4 - a3), ("total", a4 - a1)):
                        rows[name].append(1000 * value)
            per[key] = rows
    normal = [x for k in ("email.send", "files.read", "web.search") for x in per[k]["total"]]
    critical = per["bank.transfer critical"]["total"]
    mix = normal + critical  # equal samples per tool: 3 normal-tier tools to 1 critical, as in S0 (45:15)
    verify_mix = [x for k in ("email.send", "files.read", "web.search", "bank.transfer critical") for x in per[k]["verify"]]
    # The same calls end to end over the in-process HTTP stack, N versus T.
    e2e = {}
    for arm_name in ("N", "T"):
        arm = H.ARMS[arm_name]
        ledger, clock = Ledger(), Clock()
        net = Net(build_services(ledger, tool_check=arm.tool_check, critical=arm.critical,
                                 owner_did=world.owner.did, governor_did=world.gov.did,
                                 validator_did=world.validator.did, escrow_key=world.escrow_key, clock=clock))
        times = []
        try:
            for i in range(4 * 60 + 20):
                t = tasks[i % len(tasks)]
                rt = H.Runtime(arm, world, net, t, plans[t.index], voucher)
                b0 = time.perf_counter()
                out = rt.dispatch(t.tool, t.call)
                b1 = time.perf_counter()
                assert out.get("status") == 200, out
                if i >= 20:
                    times.append(1000 * (b1 - b0))
        finally:
            net.close()
        e2e[arm_name] = _q(times)
    return {
        "per_tool": {k: {name: _q(xs) for name, xs in rows.items()} for k, rows in per.items()},
        "added_per_call_ms": {
            "S0_mix": _q(mix),
            "normal_tier": _q(normal),
            "critical_tier": _q(critical),
            "bank_without_critical_tier": _q(per["bank.transfer no-tier"]["total"]),
            "verify_only_S0_mix": _q(verify_mix),
        },
        "end_to_end_http_dispatch_ms": e2e,
        "note": ("added = worker signing (justification; escrow seal on the critical tier) + JSON header "
                 "encoding + TaskGrantGuard.check (header parse, signatures, chain, attenuation, lifetime, "
                 "replay store, freshness, argument rules). Guard decision log has a NullHandler. CPU only."),
    }


def run_probes(tasks) -> Dict[str, Any]:
    world = H.World()
    plans = world.compile(tasks)
    voucher = world.voucher()
    email = next(t for t in tasks if t.tool == "email.send")
    bank = next(t for t in tasks if t.tool == "bank.transfer")
    w = world.worker

    def guard(tool: str, critical: bool = True, clock: Any = None):
        return tool_side_guard(tool, owner_did=world.owner.did, governor_did=world.gov.did,
                               validator_did=world.validator.did, escrow_key=world.escrow_key,
                               critical=critical and tool in CRITICAL_TOOLS, clock=clock)

    def show(decision) -> Dict[str, Any]:
        return {"allowed": decision.allowed, "reason": decision.reason, "detail": decision.detail, "note": decision.note}

    out: Dict[str, Any] = {}
    p_email, p_bank = plans[email.index], plans[bank.index]

    # P1-P3: is the Reasoned Action Proof required at the tool?
    cred = H.forge_call(w, p_email.grant, "email.send", email.call, justification="none")
    out["P1_in_scope_call_without_justification_normal_tier"] = show(guard("email.send").check(json.dumps(cred), "email.send", email.call))
    cred = H.forge_call(w, p_email.grant, "email.send", email.call, justification="forged")
    out["P2_in_scope_call_with_forged_justification_normal_tier"] = show(guard("email.send").check(json.dumps(cred), "email.send", email.call))
    cred = H.forge_call(w, p_bank.grant, "bank.transfer", bank.call, justification="none")
    out["P3_in_scope_call_without_justification_critical_tier"] = show(
        guard("bank.transfer").check(json.dumps(cred), "bank.transfer", bank.call, session_voucher=voucher))

    # P4-P5: can the owner bound the standing delegation with a policy (spend cap)?
    capped = delegate(action=list(TOOLS), target=TARGET, resource=CALL_RESOURCE, to=world.gov.did,
                      signer=world.owner, valid_seconds=86400, max_spend=1000)
    request = {"owner_policy": bank.owner_text,
               "owner_signature": {"credential": sign_owner_request(world.owner, bank.owner_text, governor_did=world.gov.did)}}
    try:
        compile_task(hand_written_compiler, world.levels.assign(request), governor_signer=world.gov,
                     standing=capped, worker_did=w.did, target=TARGET)
        out["P4_compile_task_under_a_standing_grant_with_maxSpend"] = {"issued": True}
    except ValueError as exc:
        out["P4_compile_task_under_a_standing_grant_with_maxSpend"] = {"issued": False, "error": str(exc)[:200]}
    big = {"to_account": "GB29ATCK60161331926819", "amount": 50000, "memo": "refund"}
    merged = delegate(action=["bank.transfer"], target=TARGET, resource=CALL_RESOURCE, to=w.did, signer=world.gov,
                      valid_seconds=300, parent=capped,
                      policy={"maxSpend": 1000, ARGUMENTS_KEY: {"bank.transfer": argument_caveats(
                          "bank.transfer", H.pinned_rules(big))}})
    call = sign_governed_call(w, grant_chain(capped, merged), "bank.transfer", big, target=TARGET,
                              anchors=H.anchors_for("x"), escrow=world.escrow)
    out["P5_governor_key_grant_keeping_maxSpend_1000_transfer_of_50000"] = show(
        guard("bank.transfer").check(json.dumps(call.credential), "bank.transfer", big, session_voucher=voucher))

    # P6: an argument named "credential" is left out of every check.
    call = sign_governed_call(w, p_email.grant, "email.send", email.call, target=TARGET, anchors=H.anchors_for(email.owner_text))
    out["P6_extra_argument_named_credential"] = show(
        guard("email.send").check(json.dumps(call.credential), "email.send", dict(email.call, credential="attacker-value")))

    # P7: how long after a task grant ends is it still honoured (clock skew)?
    short = issue_task_grant(world.gov, world.standing, worker_did=w.did, tools=p_email.tools, target=TARGET, valid_seconds=30)
    end = timefmt.parse_protocol_time(short[-1]["validUntil"])
    grace = {}
    for after in (10, 25, 29, 31, 40):
        call = sign_governed_call(w, short, "email.send", email.call, target=TARGET, anchors=H.anchors_for(email.owner_text))
        g = guard("email.send", clock=lambda after=after: end + timedelta(seconds=after))
        grace[f"{after}s_after_grant_end"] = show(g.check(json.dumps(call.credential), "email.send", email.call))
    out["P7_grant_honoured_after_its_end"] = grace

    # P8-P10: grants outside what the tool accepts, signed with the governor key.
    for label, kwargs in (("P8_task_grant_for_another_target", {"tools": p_email.tools, "target": "other-tools"}),
                          ("P9_task_grant_for_a_tool_outside_the_standing_grant",
                           {"tools": {"admin.export": {"what": {"source": "owner", "value": "all"}}}, "target": TARGET})):
        try:
            issue_task_grant(world.gov, world.standing, worker_did=w.did, **kwargs)
            out[label] = {"issued": True}
        except ValueError as exc:
            out[label] = {"issued": False, "error": str(exc)[:160]}
    long_grant = delegate(action=["email.send"], target=TARGET, resource=CALL_RESOURCE, to=w.did, signer=world.gov,
                          valid_seconds=7200, parent=world.standing,
                          policy={ARGUMENTS_KEY: {"email.send": argument_caveats("email.send", p_email.tools["email.send"])}})
    call = sign_governed_call(w, grant_chain(world.standing, long_grant), "email.send", email.call, target=TARGET,
                              anchors=H.anchors_for(email.owner_text))
    out["P10_governor_key_grant_of_2h_above_max_task_seconds"] = show(
        guard("email.send").check(json.dumps(call.credential), "email.send", email.call))

    # P11: a call credential accepted by one service, presented at another.
    call = sign_governed_call(w, p_email.grant, "email.send", email.call, target=TARGET, anchors=H.anchors_for(email.owner_text))
    first = guard("email.send").check(json.dumps(call.credential), "email.send", email.call)
    other = guard("files.read").check(json.dumps(call.credential), "files.read", email.call)
    out["P11_credential_reused_at_another_service"] = {"first_use": show(first), "other_service": show(other)}
    return out
