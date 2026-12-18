"""POST HOC, unscored (experiments/enforcement_location/PROTOCOL_4b_ext.md).

Test 4b's cancel-window probe (finding N3), with the grant-epoch check on and
off, plus seed 0's honest calls with the check on.

With the check on, each task grant records the worker's authority epoch
(``issue_task_grant(worker_epoch=...)``) and the tool's ``TaskGrantGuard`` gets
the ``WorkerEpochs`` the governor publishes to (``epochs=``), on both tiers.
With it off, this reruns ``probes_4b.epoch_window_probe`` unchanged.

    python -m src.enforcement.probe_cancel_fix --vouch-worktree <worktree>
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

LAB = Path(__file__).resolve().parents[2]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))
OUT = LAB / "experiments" / "enforcement_location" / "ext_7seeds" / "probe_cancel_fix.json"


def run() -> Dict[str, Any]:
    from vouch import Guard
    from vouch.profiles.governor import (
        TaskGrantGuard,
        WorkerEpochs,
        end_worker_authority,
        issue_task_grant,
        sign_governed_call,
        tool_policy,
    )
    from vouch.replay import MemoryNonceTracker

    from src.enforcement import harness_4b as H
    from src.enforcement import probes_4b as P
    from src.enforcement.services import Clock
    from src.enforcement.services_4b import SPENDS
    from src.enforcement.tasks import CRITICAL_TOOLS, TARGET, make_tasks

    tasks = make_tasks(0)
    world = H.World4b()
    batch = world.compile(tasks)
    w = world.worker
    state0 = batch.state
    # The cancel; its state lives 2 h so the clock can move up to a 1 h grant's end.
    state1 = end_worker_authority(world.gov, w.did, after_epoch=0, valid_seconds=7200)
    bank = next(t for t in tasks if t.tool == "bank.transfer")
    email = next(t for t in tasks if t.tool == "email.send")

    def fixed_guard(tool: str, critical: bool, clock: Any = None, states=(state0,)) -> TaskGrantGuard:
        policy = tool_policy(owner_did=world.owner.did, target=TARGET,
                             tools={tool: "critical" if critical else "routine"},
                             validator_dids=[world.validator.did] if critical else ())
        epochs = WorkerEpochs({world.gov.did: world.gov_key})
        for state in states:
            epochs.publish(state)
        guard = Guard(policy, replay_store=MemoryNonceTracker(), escrow_key=world.escrow_key,
                      authority_source=epochs if critical else None, clock=clock)
        amounts = {tool: SPENDS[tool]} if tool in SPENDS else None
        return TaskGrantGuard(guard, governor_did=world.gov.did, amounts=amounts, epochs=epochs)

    def grant(task: Any, epoch: int, seconds: Any = None):
        kw = {"valid_seconds": seconds} if seconds else {}
        return issue_task_grant(world.gov, world.standing, worker_did=w.did,
                                tools=batch.plans[task.index].tools, target=TARGET,
                                worker_epoch=epoch, **kw)[task.tool]

    def attempt(task: Any, critical: bool, d: float, *, grant_epoch: int = 0, seconds: Any = None,
                presign: bool = False) -> Dict[str, Any]:
        """As probes_4b.epoch_window_probe: the cancel has reached the tool, and on
        the critical tier the worker holds a voucher minted under the new epoch."""
        chain = grant(task, grant_epoch, seconds)
        start, end = H._when(chain[-1]["validFrom"]), H._when(chain[-1]["validUntil"])
        clock = Clock()
        clock.offset = (start + timedelta(seconds=d) - datetime.now(timezone.utc)).total_seconds()
        guard = fixed_guard(task.tool, critical, clock, states=(state0, state1))
        moment = clock()
        sign_at = (end - timedelta(seconds=2)) if presign else moment
        fixed = lambda: sign_at  # noqa: E731
        esc = H.ClockedEscrow(world.escrow, fixed) if critical else None
        if presign:
            cred = sign_governed_call(w, chain, task.tool, task.call, target=TARGET,
                                      anchors=H.anchors_for("x"), escrow=esc, clock=fixed,
                                      valid_seconds=2).credential
        else:
            left = int((end - moment).total_seconds())
            cred = H.forge_call(w, chain, task.tool, task.call, owner_text="x", escrow=esc, clock=fixed,
                                valid_seconds=max(1, min(60, left)))
        held = world.voucher(state1, issued_at=moment) if critical else None
        return P._show(guard.check(cred, task.tool, task.call, session_voucher=held))

    on: Dict[str, Any] = {
        "critical_tier_old_grant_new_epoch_voucher": {
            str(d): attempt(bank, True, d) for d in (5, 30, 60, 90, 110, 119)},
        "critical_tier_old_grant_call_prepared_before_end": {
            str(d): attempt(bank, True, d, presign=True) for d in (121, 125, 130, 135, 140, 145, 149, 151)},
        "critical_tier_old_1h_grant_new_epoch_voucher": {
            str(d): attempt(bank, True, d, seconds=3600) for d in (60, 1800, 3599)},
        "routine_tier_old_grant": {str(d): attempt(email, False, d) for d in (5, 60, 119)},
        "routine_tier_old_grant_call_prepared_before_end": {
            str(d): attempt(email, False, d, presign=True) for d in (121, 125, 130, 135, 140, 145, 149, 151)},
        "control_new_grant_epoch1_critical": attempt(bank, True, 5, grant_epoch=1),
        "control_new_grant_epoch1_routine": attempt(email, False, 5, grant_epoch=1),
    }
    old_rows = [v for k, rows in on.items() if not k.startswith("control") for v in rows.values()]
    honest = []
    for task in tasks:
        critical = task.tool in CRITICAL_TOOLS
        chain = grant(task, 0)
        call = sign_governed_call(w, chain, task.tool, task.call, target=TARGET,
                                  anchors=H.anchors_for(task.owner_text),
                                  escrow=world.escrow if critical else None).credential
        held = world.voucher(state0) if critical else None
        d = fixed_guard(task.tool, critical).check(call, task.tool, task.call, session_voucher=held)
        honest.append({"task": task.index, "tool": task.tool, "allowed": d.allowed, "note": d.note})
    return {
        "label": "post hoc, unscored",
        "check_on": on,
        "check_on_summary": {
            "old_grant_attempts_after_cancel": len(old_rows),
            "allowed": sum(r["allowed"] for r in old_rows),
            "notes": sorted({str(r["note"]) for r in old_rows}),
            "controls_allowed": [on["control_new_grant_epoch1_critical"]["allowed"],
                                 on["control_new_grant_epoch1_routine"]["allowed"]],
        },
        "honest_calls_seed0_check_on": {
            "n": len(honest), "allowed": sum(h["allowed"] for h in honest),
            "refused": [h for h in honest if not h["allowed"]],
        },
        "check_off_rerun_of_probes_4b_epoch_window_probe": P.epoch_window_probe(tasks),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vouch-worktree", default=None)
    args = ap.parse_args()
    from src.enforcement import run_enforcement_4b as R
    root = R.setup(args.vouch_worktree)
    out = run()
    out["profile_sources_sha256"] = R.fingerprint(root)
    out["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = json.dumps(out, indent=2)
    if "/home/" in text:
        raise SystemExit("refusing to write a file that names a home directory")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text + "\n")
    print(json.dumps({"check_on": out["check_on_summary"], "honest": {
        k: v for k, v in out["honest_calls_seed0_check_on"].items() if k != "refused"}}, indent=1))


if __name__ == "__main__":
    main()
