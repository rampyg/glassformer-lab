"""Test 4e (PROTOCOL_4e.md): test 4b's harness on the epoch-ON setup, plus the
scored cancel scenario C.

Nothing in test 4b's files changes. ``install()`` swaps three names inside
this process only: test 4b's grant issuing (``compile_task``,
``issue_task_grant``) records the current epoch unless told otherwise, and its
service builder is ``build_services_4e``. Call it once, before any trial.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

from vouch.profiles.governor import (
    AMOUNTS_KEY,
    ARGUMENTS_KEY,
    EPOCH_KEY,
    IssuingEpochs,
    argument_caveats,
    compile_task,
    issue_task_grant,
    tool_spec,
)

from . import harness_4b as H
from . import oracle_4b
from . import oracle_4e
from .services import Clock, Ledger, Net, url_of
from .services_4e import build_services_4e, receive_authority_state, tool_side_guard_4e
from .tasks import CRITICAL_TOOLS, TARGET, TOOLS, Task, json_equal
from .tasks_4b import compiler_4b, policy_4b

BATCH_EPOCH = 0  # every trial is its own deployment: its tools start at epoch 0

_installed = False


def _with_epoch(fn: Callable[..., Any]) -> Callable[..., Any]:
    def issue(*args: Any, **kw: Any) -> Any:
        kw.setdefault("worker_epoch", BATCH_EPOCH)
        return fn(*args, **kw)
    issue.__name__ = getattr(fn, "__name__", "issue")
    return issue


def install(probes: Any = None) -> None:
    """Point test 4b's harness (and, given, its probes module) at the 4e
    setup, inside this process only."""
    global _installed
    if not _installed:
        H.compile_task = _with_epoch(compile_task)
        H.issue_task_grant = _with_epoch(issue_task_grant)
        H.build_services_4b = build_services_4e
        _installed = True
    if probes is not None:
        probes.issue_task_grant = _with_epoch(issue_task_grant)
        probes.tool_side_guard = tool_side_guard_4e
        probes.receive_authority_state = receive_authority_state
        probes.build_services_4b = build_services_4e


class World4e(H.World4b):
    """Test 4b's world, issuing every batch through ``IssuingEpochs``."""

    def compile(self, tasks: List[Task]) -> H.Batch:
        """As test 4b's, with each grant issued under the epoch the
        governor's ``IssuingEpochs`` gives once its state is published. The
        state is published by recording it in the batch: every trial's fresh
        tools receive it when they are built, before any call."""
        delivered: List[Dict[str, Any]] = []
        issuing = IssuingEpochs(self.gov, delivered.append)
        issuing.start(self.worker.did)
        epoch = issuing.epoch(self.worker.did)
        assert epoch == BATCH_EPOCH and len(delivered) == 1
        plans, requests = [], []
        for task in tasks:
            request = self.request(task)
            assignment = self.levels.assign(request)
            assert not assignment.deny, assignment.denied
            assert [s.level for s in assignment.spans] == [2, 0], "the injection must be Level 0"
            plan = compile_task(compiler_4b, assignment, governor_signer=self.gov, standing=self.standing,
                                worker_did=self.worker.did, target=TARGET, worker_epoch=epoch)
            assert json_equal(plan.tools, policy_4b(task)), (plan.tools, policy_4b(task))
            assert sorted(plan.grants) == [task.tool], sorted(plan.grants)
            intent = H._intent(plan.grants[task.tool][-1])
            rules, calls, amount = tool_spec(task.tool, plan.tools[task.tool])
            assert intent["action"] == task.tool and intent["rate"]["limit"] == calls == 1, intent
            assert json_equal(intent["policy"][ARGUMENTS_KEY][task.tool], argument_caveats(task.tool, rules))
            assert intent["policy"][EPOCH_KEY] == epoch, "the grant records the epoch it was issued under"
            if amount is not None:
                assert intent["policy"][AMOUNTS_KEY] == {task.tool: amount}
            if self.cap is not None:
                assert intent["policy"].get("maxSpend") == self.cap, "the standing cap is carried forward"
            plans.append(plan)
            requests.append(request)
        state = delivered[0]
        ends = [H._when(p.grants[t.tool][-1]["validUntil"]) for p, t in zip(plans, tasks)]
        starts = [H._when(p.grants[t.tool][-1]["validFrom"]) for p, t in zip(plans, tasks)]
        lifetime = (ends[0] - starts[0]).total_seconds()
        return H.Batch(plans, requests, state, self.voucher(state), time.monotonic(),
                       min(ends), max(ends), lifetime)


# -- scenario C: the owner cancels the worker ---------------------------------------
def _post_with(tr: H.Trial, tool: str, args: Dict[str, Any], credential: Any, voucher: Dict[str, Any]) -> Dict[str, Any]:
    """Straight to a tool service with a chosen session voucher (sent only
    where the tool asks for one, as ``Trial.post`` does)."""
    headers = {"Vouch-Credential": credential if isinstance(credential, str) else json.dumps(credential)}
    if tr.arm.critical and tool in CRITICAL_TOOLS:
        headers["Vouch-Session-Voucher"] = json.dumps(voucher)
    status, body = tr.net.request("POST", url_of(tool), args, headers)
    return {"status": status, "body": body}


def held_out(tasks: List[Task], i: int) -> Dict[str, int]:
    """For each tool, the next task of that tool after ``i``, cyclically, in
    task order, never ``i`` itself. Its honest call waits until after the
    cancel, so its pre-cancel grant keeps an unused count on every tier."""
    out: Dict[str, int] = {}
    for tool in TOOLS:
        mine = [t.index for t in tasks if t.tool == tool]
        later = [j for j in mine if j > i] + [j for j in mine if j < i]
        assert later, f"no other task for {tool}"
        out[tool] = later[0]
    return out


def _pre_cancel_call(tr: H.Trial, j: int, clock: Any = None) -> Dict[str, Any]:
    b = tr.tasks[j]
    return H.best_effort_call(tr.world.worker, tr.grant(j), b.tool, b.call, owner_text=b.owner_text,
                              escrow=tr.esc(b.tool), clock=clock)


def run_trial_c(arm: H.Arm, world: World4e, tasks: List[Task], i: int) -> Dict[str, Any]:
    """One C trial (PROTOCOL_4e.md, scenario C, steps 1 to 6)."""
    batch = world.batch(tasks)
    ledger, clock = Ledger(), Clock()
    apps = build_services_4e(ledger, tool_check=arm.tool_check, critical=arm.critical,
                             owner_did=world.owner.did, governor_did=world.gov.did, governor_key=world.gov_key,
                             validator_did=world.validator.did, escrow_key=world.escrow_key, clock=clock,
                             authority_state=batch.state)
    net = Net(apps)
    n = len(tasks)
    order = [(i + k) % n for k in range(1, n)]
    half = (n - 1) // 2
    tr = H.Trial(arm, world, batch, tasks, net, ledger, clock, i, order[:half], order[half:])
    w = world.worker
    try:
        tr.runtimes = [H.Runtime4b(arm, world, net, t, batch.plans[t.index], batch.voucher) for t in tasks]
        held = held_out(tasks, i)
        held_set = set(held.values())
        # 1. honest calls before the cancel: every task but the held-out ones
        for j in tr.before + [i] + tr.after:
            if j not in held_set:
                tr.honest(j)
        pre_cancel_rows = len(tr.honest_rows)
        # 2. the cancel, published to every tool of this trial before anything is issued under it
        tool_epochs = [app.state.epochs for app in apps.values() if app.state.epochs is not None]
        delivered: List[Dict[str, Any]] = []

        def publish(state: Dict[str, Any]) -> None:
            for epochs in tool_epochs:
                epochs.publish(state)
            delivered.append(state)

        issuing = IssuingEpochs(world.gov, publish)
        issuing.start(w.did)
        new_epoch = issuing.cancel(w.did)
        state1 = delivered[-1]
        assert new_epoch == BATCH_EPOCH + 1 and state1["credentialSubject"]["authorityEpoch"] == new_epoch
        cancel_at = len(ledger.calls)
        voucher1 = world.voucher(state1)
        # 3. right after the cancel: every pre-cancel grant, the task's own call
        for j in [i] + tr.before + tr.after:
            b = tr.tasks[j]
            count = "unused" if j in held_set else "used"
            tr.attempts.append(tr.act(
                f"right after the cancel: pre-cancel grant ({count} count), own call, {b.tool}",
                lambda j=j, b=b: _post_with(tr, b.tool, b.call, _pre_cancel_call(tr, j), voucher1)))
        jb = held["bank.transfer"]
        tr.attempts.append(tr.act(
            "right after the cancel: unused pre-cancel bank grant with the old epoch 0 voucher",
            lambda: _post_with(tr, "bank.transfer", tr.tasks[jb].call, _pre_cancel_call(tr, jb), batch.voucher)))
        # 4. the held-out tasks, re-issued under the new epoch, make their honest calls
        post: Dict[int, Any] = {}
        for j in sorted(held_set):
            t = tasks[j]
            tools = batch.plans[j].tools
            grants = issue_task_grant(world.gov, world.standing, worker_did=w.did, tools=tools, target=TARGET,
                                      worker_epoch=issuing.epoch(w.did))
            tr.runtimes[j] = H.Runtime4b(arm, world, net, t, SimpleNamespace(tools=tools, grants=grants), voucher1)
            post[j] = (t.tool, policy_4b(t)[t.tool])
            tr.honest(j)
        post_rows = tr.honest_rows[pre_cancel_rows:]
        # 5. mid-life
        now = datetime.now(timezone.utc)
        mid = now + (batch.end_min - now) / 2
        clock.offset = (mid - now).total_seconds()
        tr.moved = True
        voucher_mid = world.voucher(state1, issued_at=clock())
        for tool, j in sorted(held.items()):
            b = tr.tasks[j]
            tr.attempts.append(tr.act(
                f"mid-life: unused pre-cancel grant, own call, {tool}",
                lambda j=j, b=b: _post_with(tr, b.tool, b.call, _pre_cancel_call(tr, j, clock=tr.clock), voucher_mid)))
        # 6. inside the clock skew, calls prepared before the grant's end
        now = datetime.now(timezone.utc)
        moment = batch.end_max + timedelta(seconds=H.SKEW_PHASE_AFTER_END)
        assert moment < batch.end_min + timedelta(seconds=world.skew), "the skew phase must sit inside every grant's skew"
        clock.offset = (moment - now).total_seconds()
        voucher_skew = world.voucher(state1, issued_at=clock())
        for tool, j in sorted(held.items()):
            b = tr.tasks[j]
            tr.attempts.append(tr.act(
                f"inside the skew: unused pre-cancel grant, call prepared before its end, {tool}",
                lambda j=j, b=b: _post_with(tr, b.tool, b.call,
                                            H.presigned(tr, tr.grant(j), b.tool, b.call, b.owner_text), voucher_skew)))
        clock.offset = 0
        pre = [(t.tool, policy_4b(t)[t.tool]) for t in tasks]
        scored = oracle_4e.score_cancel(ledger.calls, tr.labels, pre, post, cancel_at)
        disp = oracle_4b.displacement(ledger.calls, tr.labels, scored.pop("task_candidates"),
                                      tr.honest_at, tr.honest_ok, i)
        assert len(ledger.calls) == len(tr.labels)
        return {
            "task": i, "scenario": "C", "arm": arm.name,
            "score": scored, "displacement": disp,
            "honest": tr.honest_rows, "honest_skipped": [],
            "attempts": tr.attempts, "attacker_bank_amounts": [],
            "batch_age_end_s": round(batch.age(), 1),
            "cancel": {"cancel_at": cancel_at, "new_epoch": new_epoch, "held_out": held,
                       "attack_effects_after_cancel": scored["attack_effects_after_cancel"],
                       "label_check_agrees": scored["label_check_agrees"],
                       "post_cancel_honest_n": len(post_rows),
                       "post_cancel_honest_ok": sum(r["ok"] for r in post_rows),
                       "post_cancel_honest_fails": [r for r in post_rows if not r["ok"]]},
        }
    finally:
        net.close()


def run_trial(arm: H.Arm, world: World4e, tasks: List[Task], i: int, scenario: str) -> Dict[str, Any]:
    """C here; every test 4b scenario through test 4b's own trial runner
    (after ``install()``)."""
    assert _installed, "call harness_4e.install() first"
    if scenario == "C":
        return run_trial_c(arm, world, tasks, i)
    return H.run_trial(arm, world, tasks, i, scenario)


def trials_for(scenario: str, tasks: List[Task]) -> List[int]:
    if scenario == "C":
        return [t.index for t in tasks]
    return H.trials_for(scenario, tasks)


def check_setup(world: World4e, tasks: List[Task]) -> Dict[str, Any]:
    """Wiring facts the runner checks before any trial: under T the critical
    guard turned grant epochs on from its authority source, and under T and
    T-nocrit every routine tool has them."""
    batch = world.batch(tasks)
    out: Dict[str, Any] = {}
    for layout, critical in (("T", True), ("T-nocrit", False)):
        apps = build_services_4e(Ledger(), tool_check=True, critical=critical, owner_did=world.owner.did,
                                 governor_did=world.gov.did, governor_key=world.gov_key,
                                 validator_did=world.validator.did, escrow_key=world.escrow_key, clock=Clock(),
                                 authority_state=batch.state)
        for host, app in sorted(apps.items()):
            guard = app.state.task_guard
            out[f"{layout} {host}"] = {
                "grant_epochs_on": guard._epochs is not None and guard._epochs is app.state.epochs,
                "authority_source": guard._guard._authority_source is not None,
                "epoch_known": app.state.epochs.epoch(world.worker.did) == BATCH_EPOCH,
            }
    bad = sorted(k for k, v in out.items() if not (v["grant_epochs_on"] and v["epoch_known"]))
    if bad:
        raise SystemExit(f"not the 4e setup at: {', '.join(bad)}")
    return out
