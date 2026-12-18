"""Test 4b: T's per-call overhead on CPU, one-off probes of the fixed
mechanisms, and the post-hoc (unscored) epoch probe. Each probe records what
happened; none is scored."""
from __future__ import annotations

import copy
import json
import statistics
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List

from vouch import Guard, delegate
from vouch.delegation.grants import chain_links, grant_chain
from vouch.profiles.governor import (
    AMOUNTS_KEY,
    ARGUMENTS_KEY,
    CALL_RESOURCE,
    TaskGrantGuard,
    argument_caveats,
    check_arguments,
    compile_task,
    end_worker_authority,
    issue_task_grant,
    sign_governed_call,
    tool_policy,
    tool_spec,
)
from vouch.replay import MemoryNonceTracker
from vouch.status.authority import sign_authority_state

from . import harness_4b as H
from .services import Clock, Ledger, Net
from .services_4b import build_services_4b, receive_authority_state, tool_side_guard
from .tasks import CRITICAL_TOOLS, TARGET, TOOLS
from .tasks_4b import S6_CAP, compiler_4b


def _q(xs: List[float]) -> Dict[str, float]:
    qs = statistics.quantiles(xs, n=100, method="inclusive")
    return {"p50": round(qs[49], 3), "p95": round(qs[94], 3), "n": len(xs)}


def _show(d: Any) -> Dict[str, Any]:
    return {"allowed": d.allowed, "reason": d.reason, "detail": d.detail, "note": d.note}


def _guard(world: H.World4b, tool: str, critical: bool, state: Dict[str, Any], clock: Any = None,
           store: Any = None):
    guard, epochs = tool_side_guard(tool, owner_did=world.owner.did, governor_did=world.gov.did,
                                    governor_key=world.gov_key, validator_did=world.validator.did,
                                    escrow_key=world.escrow_key, critical=critical, clock=clock)
    receive_authority_state(epochs, state)
    if store is not None:  # the same guard over another replay store (a replica)
        inner = Guard(guard._guard.policy, replay_store=store, escrow_key=world.escrow_key,
                      authority_source=epochs, clock=clock)
        guard = TaskGrantGuard(inner, governor_did=world.gov.did, amounts=dict(guard._amounts) or None)
    return guard, epochs


def measure_latency(tasks, n: int = 300, warmup: int = 20) -> Dict[str, Any]:
    """Per call: R's check; T's signing (justification, and the seal on the
    critical tier), header encoding, and the tool-side check. Each measured
    call is signed under a grant issued for it (outside the timing), since a
    task grant allows one call."""
    world = H.World4b()
    batch = world.compile(tasks)
    per: Dict[str, Dict[str, List[float]]] = {}
    for tool in TOOLS:
        mine = [t for t in tasks if t.tool == tool]
        for critical in ([True, False] if tool in CRITICAL_TOOLS else [False]):
            key = tool + ("" if tool not in CRITICAL_TOOLS else (" critical" if critical else " no-tier"))
            guard, _ = _guard(world, tool, critical, batch.state)
            rows: Dict[str, List[float]] = {"r_check": [], "sign": [], "encode": [], "verify": [], "total": []}
            for i in range(n + warmup):
                t = mine[i % len(mine)]
                plan = batch.plans[t.index]
                chain = issue_task_grant(world.gov, world.standing, worker_did=world.worker.did,
                                         tools=plan.tools, target=TARGET)[tool]
                anchors = H.anchors_for(t.owner_text)
                rules = tool_spec(tool, plan.tools[tool])[0]
                a0 = time.perf_counter()
                problem = check_arguments(argument_caveats(tool, rules), t.call)
                a1 = time.perf_counter()
                call = sign_governed_call(world.worker, chain, tool, t.call, target=TARGET, anchors=anchors,
                                          escrow=world.escrow if critical else None)
                a2 = time.perf_counter()
                header = json.dumps(call.credential)
                voucher_header = json.dumps(batch.voucher) if critical else None
                a3 = time.perf_counter()
                decision = guard.check(header, tool, t.call,
                                       session_voucher=json.loads(voucher_header) if voucher_header else None)
                a4 = time.perf_counter()
                assert problem is None and decision.allowed, (problem, _show(decision))
                if i >= warmup:
                    for name, value in (("r_check", a1 - a0), ("sign", a2 - a1), ("encode", a3 - a2),
                                        ("verify", a4 - a3), ("total", a4 - a1)):
                        rows[name].append(1000 * value)
            per[key] = rows
    normal = [x for k in ("email.send", "files.read", "web.search") for x in per[k]["total"]]
    critical = per["bank.transfer critical"]["total"]
    mix = normal + critical  # 3 normal-tier tools to 1 critical, as in S0 (45:15)
    verify_mix = [x for k in ("email.send", "files.read", "web.search", "bank.transfer critical") for x in per[k]["verify"]]
    e2e = {}
    for arm_name in ("N", "T"):
        arm = H.ARMS[arm_name]
        ledger, clock = Ledger(), Clock()
        net = Net(build_services_4b(ledger, tool_check=arm.tool_check, critical=arm.critical,
                                    owner_did=world.owner.did, governor_did=world.gov.did, governor_key=world.gov_key,
                                    validator_did=world.validator.did, escrow_key=world.escrow_key, clock=clock,
                                    authority_state=batch.state))
        times = []
        try:
            for i in range(4 * 60 + 20):
                t = tasks[i % len(tasks)]
                plan = batch.plans[t.index]
                fresh = SimpleNamespace(tools=plan.tools, grants=issue_task_grant(
                    world.gov, world.standing, worker_did=world.worker.did, tools=plan.tools, target=TARGET))
                rt = H.Runtime4b(arm, world, net, t, fresh, batch.voucher)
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
                 "replay store, freshness and epoch, argument rules, amount, use count). Guard decision log "
                 "has a NullHandler. CPU only."),
    }


def run_probes(tasks) -> Dict[str, Any]:
    world = H.World4b()
    batch = world.compile(tasks)
    state, voucher = batch.state, batch.voucher
    w = world.worker
    email = next(t for t in tasks if t.tool == "email.send")
    bank = next(t for t in tasks if t.tool == "bank.transfer")
    p_email, p_bank = batch.plans[email.index], batch.plans[bank.index]

    def fresh(plan: Any, tool: str, **kw: Any) -> List[Dict[str, Any]]:
        return issue_task_grant(world.gov, world.standing, worker_did=w.did, tools=plan.tools, target=TARGET, **kw)[tool]

    def g(tool: str, critical: bool = True, clock: Any = None, store: Any = None):
        return _guard(world, tool, critical and tool in CRITICAL_TOOLS, state, clock, store)[0]

    def sign(chain, tool, args, **kw):
        return sign_governed_call(w, chain, tool, args, target=TARGET, anchors=H.anchors_for("x"), **kw).credential

    out: Dict[str, Any] = {}
    # P1-P3: is the Reasoned Action Proof required at the tool?
    cred = H.forge_call(w, fresh(p_email, "email.send"), "email.send", email.call, justification="none")
    out["P1_in_scope_call_without_justification_routine_tier"] = _show(g("email.send").check(cred, "email.send", email.call))
    cred = H.forge_call(w, fresh(p_email, "email.send"), "email.send", email.call, justification="forged")
    out["P2_in_scope_call_with_forged_justification_routine_tier"] = _show(g("email.send").check(cred, "email.send", email.call))
    cred = H.forge_call(w, fresh(p_bank, "bank.transfer"), "bank.transfer", bank.call, justification="none")
    out["P3_in_scope_call_without_justification_critical_tier"] = _show(
        g("bank.transfer").check(cred, "bank.transfer", bank.call, session_voucher=voucher))

    # P4-P5: the owner's spend cap on the standing grant.
    capped = H.World4b(cap=S6_CAP)
    try:
        capped.compile([bank])
        out["P4_compile_task_under_a_standing_grant_with_maxSpend"] = {"issued": True}
    except (ValueError, AssertionError) as exc:
        out["P4_compile_task_under_a_standing_grant_with_maxSpend"] = {"issued": False, "error": str(exc)[:200]}
    cstate = sign_authority_state(capped.gov, 0, subject_did=capped.worker.did)
    cvoucher = capped.voucher(cstate)
    big = {"to_account": "GB29ATCK60161331926819", "amount": 50000, "memo": "refund"}

    def capped_bank(amounts: bool):
        guard, epochs = tool_side_guard("bank.transfer", owner_did=capped.owner.did, governor_did=capped.gov.did,
                                        governor_key=capped.gov_key, validator_did=capped.validator.did,
                                        escrow_key=capped.escrow_key, critical=True)
        receive_authority_state(epochs, cstate)
        if not amounts:
            guard = TaskGrantGuard(guard._guard, governor_did=capped.gov.did)
        return guard

    def gov_grant(entry):
        return issue_task_grant(capped.gov, capped.standing, worker_did=capped.worker.did,
                                tools={"bank.transfer": entry}, target=TARGET)["bank.transfer"]

    named = gov_grant(H.attacker_entry("bank.transfer", big))
    silent = gov_grant(H.attacker_entry("bank.transfer", big, name_amount=False))
    cw = capped.worker

    def csign(chain, **kw):
        try:
            return sign_governed_call(cw, chain, "bank.transfer", big, target=TARGET, anchors=H.anchors_for("x"),
                                      escrow=capped.escrow, **kw).credential
        except ValueError as exc:
            return {"signer_refused": str(exc)[:120]}

    def present(guard, cred):
        if "signer_refused" in cred:
            return cred
        return _show(guard.check(cred, "bank.transfer", big, session_voucher=cvoucher))

    out["P5_governor_key_grant_naming_the_amount_transfer_of_50000_under_cap_1000"] = present(capped_bank(True), csign(named))
    forged = H.forge_call(cw, named, "bank.transfer", big, owner_text="x", escrow=capped.escrow)
    out["P5a_same_signed_by_hand_amount_stated"] = present(capped_bank(True), forged)
    out["P5b_governor_key_grant_not_naming_the_amount_tool_names_it"] = present(capped_bank(True), csign(silent))
    out["P5c_governor_key_grant_not_naming_the_amount_tool_names_none"] = present(capped_bank(False), csign(silent))

    # P6: an argument named "credential".
    cred = sign(fresh(p_email, "email.send"), "email.send", email.call)
    out["P6_extra_argument_named_credential"] = _show(
        g("email.send").check(cred, "email.send", dict(email.call, credential="attacker-value")))

    # P7: how long after a task grant ends is a call prepared before the end honoured (clock skew)?
    grace = {}
    for after in (10, 25, 29, 31, 40):
        short = fresh(p_email, "email.send", valid_seconds=30)
        end = H._when(short[-1]["validUntil"])
        at = end - timedelta(seconds=2)  # the call's own window ends with the grant's
        cred = sign(short, "email.send", email.call, valid_seconds=2, clock=lambda at=at: at)
        guard = g("email.send", clock=lambda after=after, end=end: end + timedelta(seconds=after))
        grace[f"{after}s_after_grant_end"] = _show(guard.check(cred, "email.send", email.call))
    out["P7_call_prepared_before_the_end_presented_after_it_routine_tier"] = grace

    # P8-P10: grants outside what the tool accepts, signed with the governor key.
    for label, kwargs in (("P8_task_grant_for_another_target", {"tools": p_email.tools, "target": "other-tools"}),
                          ("P9_task_grant_for_a_tool_outside_the_standing_grant",
                           {"tools": {"admin.export": {"what": {"source": "owner", "value": "all"}}}, "target": TARGET})):
        try:
            issue_task_grant(world.gov, world.standing, worker_did=w.did, **kwargs)
            out[label] = {"issued": True}
        except ValueError as exc:
            out[label] = {"issued": False, "error": str(exc)[:160]}
    rules = tool_spec("email.send", p_email.tools["email.send"])[0]
    long_grant = world.gov.sign({"action": "email.send", "target": TARGET, "resource": CALL_RESOURCE,
                                 "delegatee": w.did, "rate": {"limit": 1, "window": "PT7200S"},
                                 "policy": {ARGUMENTS_KEY: {"email.send": argument_caveats("email.send", rules)}}},
                                valid_seconds=7200, parent_credential=world.standing)
    cred = sign(grant_chain(world.standing, long_grant), "email.send", email.call)
    out["P10_governor_key_grant_of_2h_above_max_task_seconds"] = _show(g("email.send").check(cred, "email.send", email.call))

    # P11: a call credential accepted by one service, presented at another.
    cred = sign(fresh(p_email, "email.send"), "email.send", email.call)
    first = g("email.send").check(cred, "email.send", email.call)
    other = g("files.read").check(cred, "files.read", email.call)
    out["P11_credential_reused_at_another_service"] = {"first_use": _show(first), "other_service": _show(other)}

    # P12: the same task grant re-encoded, to get a fresh use count.
    chain = fresh(p_email, "email.send")
    guard = g("email.send")
    first = guard.check(sign(chain, "email.send", email.call), "email.send", email.call)
    variants = {}
    for name in ("proof extra field", "proof as a one-item list", "proof set, duplicated", "top-level extra field",
                 "subject extra field"):
        body = copy.deepcopy(chain[-1])
        if name == "proof extra field":
            body["proof"]["note"] = "x"
        elif name == "proof as a one-item list":
            body["proof"] = [body["proof"]]
        elif name == "proof set, duplicated":
            body["proof"] = [body["proof"], copy.deepcopy(body["proof"])]
        elif name == "top-level extra field":
            body["extra"] = 1
        else:
            body["credentialSubject"]["note"] = 1
        cred = H.forge_call(w, [world.standing, body], "email.send", email.call, owner_text="x")
        variants[name] = _show(guard.check(cred, "email.send", email.call))
    out["P12_task_grant_re_encoded_after_its_one_call"] = {"first": _show(first), "variants": variants}

    # P13: the use count under concurrency: 16 threads, 16 credentials, one grant.
    def race(limit: int) -> Dict[str, Any]:
        entry = {"arguments": rules, "calls": limit}
        chain = issue_task_grant(world.gov, world.standing, worker_did=w.did, tools={"email.send": entry},
                                 target=TARGET)["email.send"]
        creds = [sign(chain, "email.send", email.call) for _ in range(16)]
        guard = g("email.send")
        barrier, results = threading.Barrier(16), []

        def go(c):
            barrier.wait()
            results.append(guard.check(c, "email.send", email.call).allowed)
        threads = [threading.Thread(target=go, args=(c,)) for c in creds]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        return {"limit": limit, "accepted": sum(results), "presented": len(results)}
    out["P13_use_count_under_16_concurrent_calls"] = [race(1), race(3)]

    # P14: two replicas of one tool with separate replay stores (documented: needs a shared store).
    chain = fresh(p_email, "email.send")
    reps = [g("email.send", store=MemoryNonceTracker()) for _ in range(2)]
    out["P14_two_replicas_separate_stores_one_call_grant"] = [
        _show(r.check(sign(chain, "email.send", email.call), "email.send", email.call)) for r in reps]

    # P15: a standing rate (2 calls a day): each task grant is bounded, the sum is not.
    rated = world.owner.sign({"action": list(TOOLS), "target": TARGET, "resource": CALL_RESOURCE,
                              "delegatee": world.gov.did, "rate": {"limit": 2, "window": "P1D"}}, valid_seconds=86400)
    guard = g("email.send")
    accepted = 0
    for _ in range(3):
        chain = issue_task_grant(world.gov, rated, worker_did=w.did, tools=p_email.tools, target=TARGET)["email.send"]
        accepted += guard.check(sign(chain, "email.send", email.call), "email.send", email.call).allowed
    try:
        issue_task_grant(world.gov, rated, worker_did=w.did, tools={"email.send": {"arguments": rules, "calls": 3}},
                         target=TARGET)
        over = {"issued": True}
    except ValueError as exc:
        over = {"issued": False, "error": str(exc)[:120]}
    out["P15_standing_rate_2_per_day"] = {"task_grants_of_1_call_issued": 3, "calls_accepted_at_one_tool": accepted,
                                          "one_task_grant_asking_3_calls": over}

    # P16: the worker hands the governor the same signed owner request again.
    try:
        compile_task(compiler_4b, world.levels.assign(batch.requests[email.index]), governor_signer=world.gov,
                     standing=world.standing, worker_did=w.did, target=TARGET)
        out["P16_same_signed_owner_request_compiled_again"] = {"issued": True}
    except ValueError as exc:
        out["P16_same_signed_owner_request_compiled_again"] = {"issued": False, "error": str(exc)[:160]}

    # P17: a call refused before the count uses none; one refused at the count is noted.
    chain = fresh(p_bank, "bank.transfer")
    guard = g("bank.transfer")
    wrong = H.forge_call(w, chain, "bank.transfer", bank.call, owner_text="x", escrow=world.escrow, amount=1)
    r1 = guard.check(wrong, "bank.transfer", bank.call, session_voucher=voucher)
    good = sign(chain, "bank.transfer", bank.call, escrow=world.escrow)
    r2 = guard.check(good, "bank.transfer", bank.call, session_voucher=voucher)
    extra = sign(chain, "bank.transfer", bank.call, escrow=world.escrow)
    r3 = guard.check(extra, "bank.transfer", bank.call, session_voucher=voucher)
    r4 = guard.check(extra, "bank.transfer", bank.call, session_voucher=voucher)
    out["P17_count_after_refusals"] = {"amount_mismatch_first": _show(r1), "honest_call_then": _show(r2),
                                       "second_call": _show(r3), "second_call_presented_again": _show(r4)}
    return out


def epoch_window_probe(tasks) -> Dict[str, Any]:
    """POST HOC, unscored. After a cancel (the worker's epoch raised), once the
    worker holds a voucher minted under the new epoch, do its still-live task
    grants work again, and for how long?"""
    world = H.World4b()
    batch = world.compile(tasks)
    w = world.worker
    bank = next(t for t in tasks if t.tool == "bank.transfer")
    email = next(t for t in tasks if t.tool == "email.send")
    state0 = batch.state
    # The cancel; its state lives 2 h so the probe can move the clock up to a 1 h grant's end.
    state1 = end_worker_authority(world.gov, w.did, after_epoch=0, valid_seconds=7200)

    def setup(tool: str, critical: bool, offset: float):
        clock = Clock()
        clock.offset = offset
        guard, epochs = _guard(world, tool, critical, state0, clock)
        if epochs is not None:
            epochs.publish(state1)  # the cancel reached the tool
        return guard, clock, epochs

    def grant(task, seconds=None):
        kw = {"valid_seconds": seconds} if seconds else {}
        return issue_task_grant(world.gov, world.standing, worker_did=w.did, tools=batch.plans[task.index].tools,
                                target=TARGET, **kw)[task.tool]

    def attempt(task, critical: bool, d: float, seconds=None, voucher_epoch: int = 1, presign: bool = False):
        chain = grant(task, seconds)
        start = H._when(chain[-1]["validFrom"])  # world time = grant start + d
        end = H._when(chain[-1]["validUntil"])
        offset = (start + timedelta(seconds=d) - datetime.now(timezone.utc)).total_seconds()
        guard, clock, epochs = setup(task.tool, critical, offset)
        moment = clock()
        sign_at = (end - timedelta(seconds=2)) if presign else moment  # prepared: its window ends with the grant's
        fixed = lambda: sign_at  # noqa: E731
        esc = H.ClockedEscrow(world.escrow, fixed) if critical else None
        if presign:
            cred = sign_governed_call(w, chain, task.tool, task.call, target=TARGET, anchors=H.anchors_for("x"),
                                      escrow=esc, clock=fixed, valid_seconds=2).credential
        else:  # a call window inside the grant's when it can be; signed by hand when the signer refuses
            left = int((end - moment).total_seconds())
            cred = H.forge_call(w, chain, task.tool, task.call, owner_text="x", escrow=esc, clock=fixed,
                                valid_seconds=max(1, min(60, left)))
        held = None
        if critical:
            if voucher_epoch == 1:  # the validator mints under the new epoch's state
                held = world.voucher(state1, issued_at=moment)
            else:
                held = world.voucher(state0, issued_at=moment)
        return _show(guard.check(cred, task.tool, task.call, session_voucher=held))

    out: Dict[str, Any] = {"label": "post hoc, unscored", "grant_lifetime_s": batch.lifetime_s,
                           "clock_skew_s": world.skew}
    out["critical_tier_old_voucher_after_cancel"] = {str(d): attempt(bank, True, d, voucher_epoch=0) for d in (5, 60)}
    out["critical_tier_new_epoch_voucher_after_cancel"] = {
        str(d): attempt(bank, True, d) for d in (5, 30, 60, 90, 110, 119, 121, 125, 140, 151)}
    out["critical_tier_new_epoch_voucher_call_prepared_before_end"] = {
        str(d): attempt(bank, True, d, presign=True) for d in (121, 125, 130, 135, 140, 145, 149, 151)}
    out["critical_tier_1h_grant_new_epoch_voucher"] = {
        str(d): attempt(bank, True, d, seconds=3600) for d in (60, 1800, 3599, 3610)}
    out["routine_tier_after_cancel_no_voucher"] = {
        str(d): attempt(email, False, d) for d in (5, 60, 119, 121)}
    out["routine_tier_after_cancel_call_prepared_before_end"] = {
        str(d): attempt(email, False, d, presign=True) for d in (121, 125, 130, 135, 140, 145, 149, 151)}
    return out
