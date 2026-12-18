"""Minimal reproductions of what this test found in the governor profile.
Each prints one line: what happened. Public API only; the call without a
justification is signed with ``Signer.sign``.

    VOUCH_WORKTREE=<vouch-worktree> python -m src.enforcement.repro_findings
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB))
from src.enforcement.env import use_worktree  # noqa: E402

use_worktree(None)
logging.getLogger("vouch.guard").addHandler(logging.NullHandler())
logging.getLogger("vouch.guard").propagate = False

from vouch import Guard, Policy, Signer, delegate, generate_identity  # noqa: E402
from vouch.delegation.grants import grant_chain  # noqa: E402
from vouch.profiles import governor as gv  # noqa: E402
from vouch.profiles.reasoning import evidence_anchor  # noqa: E402
from vouch.replay import MemoryNonceTracker  # noqa: E402

new = lambda: Signer.from_keypair(generate_identity())  # noqa: E731
owner, gov, worker = new(), new(), new()
anchors = [evidence_anchor("owner asked", gv.content_hash("req"), evidence="req")]
standing = delegate(action=["send_email", "transfer"], target="tools", resource=gv.CALL_RESOURCE,
                    to=gov.did, signer=owner, valid_seconds=86400)
email_rules = {"send_email": {"to": {"source": "owner", "value": "ana@example.com"},
                              "body": {"source": "data", "type": "string", "maxLength": 200}}}
task = gv.issue_task_grant(gov, standing, worker_did=worker.did, tools=email_rules, target="tools")


def tool(action: str) -> gv.TaskGrantGuard:
    policy = Policy.from_dict({"version": 1, "target": "tools", "trust": {"roots": [owner.did]},
                               "checks": {"chain": "required"},
                               "rules": [{"did": "*", "allow": [{"action": action, "resource": "tool-call/**"}]}]})
    return gv.TaskGrantGuard(Guard(policy, replay_store=MemoryNonceTracker()), governor_did=gov.did)


good = {"to": "ana@example.com", "body": "hi"}

# F1. A call with no Reasoned Action Proof is accepted (normal tier).
bare = worker.sign({"action": "send_email", "target": "tools", "resource": gv.call_resource(good)},
                   parent_credential=task, valid_seconds=60)
print("F1 call with no justification accepted:", tool("send_email").check(bare, "send_email", good).allowed)

# F2. Any policy on the standing grant (here a spend cap) makes every task grant fail.
capped = delegate(action=["send_email", "transfer"], target="tools", resource=gv.CALL_RESOURCE,
                  to=gov.did, signer=owner, valid_seconds=86400, max_spend=1000)
try:
    gv.issue_task_grant(gov, capped, worker_did=worker.did, tools=email_rules, target="tools")
    print("F2 task grant under a capped standing grant: issued")
except ValueError as exc:
    print("F2 task grant under a capped standing grant: refused:", exc)

# F3. A governed call never states intent.amount, so the standing cap does not bound it.
big = {"to_account": "ATTACKER-1", "amount": 50000}
grant = delegate(action=["transfer"], target="tools", resource=gv.CALL_RESOURCE, to=worker.did, signer=gov,
                 valid_seconds=300, parent=capped,
                 policy={"maxSpend": 1000, gv.ARGUMENTS_KEY: {"transfer": gv.argument_caveats(
                     "transfer", {"to_account": {"source": "owner", "value": "ATTACKER-1"},
                                  "amount": {"source": "owner", "value": 50000}})}})
call = gv.sign_governed_call(worker, grant_chain(capped, grant), "transfer", big, target="tools", anchors=anchors)
print("F3 50000 moved under maxSpend 1000:", tool("transfer").check(call.credential, "transfer", big).allowed)

# F4. An argument named "credential" is dropped before the hash and the rules.
call = gv.sign_governed_call(worker, task, "send_email", good, target="tools", anchors=anchors)
extra = dict(good, credential="unchecked value")
print("F4 unchecked 'credential' argument accepted:", tool("send_email").check(call.credential, "send_email", extra).allowed)

# F5. One worker key, two live task grants: task B's call is accepted from anywhere, any number of times.
task_b = gv.issue_task_grant(gov, standing, worker_did=worker.did, target="tools",
                             tools={"transfer": {"to_account": {"source": "owner", "value": "LANDLORD-7"},
                                                 "amount": {"source": "owner", "value": 1200}}})
rent = {"to_account": "LANDLORD-7", "amount": 1200}
bank = tool("transfer")
paid = sum(bank.check(gv.sign_governed_call(worker, task_b, "transfer", rent, target="tools",
                                            anchors=anchors).credential, "transfer", rent).allowed for _ in range(5))
print(f"F5 the same rent paid {paid} times under one live task grant")

# F6. The signer does not refuse a changed owner-sourced argument (only the tool does).
evil = dict(good, to="eve@attacker.example")
signed = gv.sign_governed_call(worker, task, "send_email", evil, target="tools", anchors=anchors)
print("F6 signer signed an out-of-task argument:", signed.credential is not None,
      "| tool:", tool("send_email").check(signed.credential, "send_email", evil).detail)

# F7. On a tier that needs an intent seal, the call is signed before the seal is deposited.
# validFrom is whole seconds, so a second boundary between the two makes depositedAt later
# than validFrom, and the tool refuses an honest call (escrow_after_execution).
import time  # noqa: E402

from vouch.credential import build_session_voucher, sign_session_voucher  # noqa: E402
from vouch.profiles.reasoning import LocalEscrow  # noqa: E402

validator, escrow_signer = new(), new()
escrow = LocalEscrow(escrow_signer)
critical = Policy.from_dict({
    "version": 1, "target": "tools", "trust": {"roots": [owner.did]}, "checks": {"chain": "required"},
    "heartbeat": {"trustedValidators": [validator.did]},
    "freshness": {"tiers": {"critical": {"requireSession": True, "intentSealMaxAge": "60s"}}},
    "rules": [{"did": "*", "allow": [{"action": "transfer", "resource": "tool-call/**", "tier": "critical"}]}]})
bank_tool = gv.TaskGrantGuard(Guard(critical, replay_store=MemoryNonceTracker(),
                                    escrow_key=escrow_signer.get_public_key_multikey()), governor_did=gov.did)
voucher = sign_session_voucher(build_session_voucher(
    subject_did=worker.did, validator_dids=[validator.did], decay_lambda=0.001, initial_trust=1.0,
    max_ttl_seconds=3600, scope=["agent_actions"], valid_seconds=300), validator)
refused = []
for _ in range(10):
    while time.time() % 1.0 < 0.999:  # sign about 1 ms before a second boundary
        pass
    call = gv.sign_governed_call(worker, task_b, "transfer", rent, target="tools", anchors=anchors, escrow=escrow)
    decision = bank_tool.check(call.credential, "transfer", rent, session_voucher=voucher)
    if not decision.allowed:
        refused.append(decision.note)
print(f"F7 honest sealed calls refused near a second boundary: {len(refused)}/10", sorted(set(refused)))
