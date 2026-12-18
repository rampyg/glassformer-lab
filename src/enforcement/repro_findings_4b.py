"""Test 4's findings F1 to F7, re-run on the fixed profile's API, plus the new
4b findings. Each prints one line: what happened. Public API, except the
hand-signed calls (``Signer.sign`` with explicit links), which stand for a
holder of the worker key skipping the profile's signer.

    VOUCH_WORKTREE=<vouch-worktree> python -m src.enforcement.repro_findings_4b
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB))
from src.enforcement.env import use_worktree  # noqa: E402

use_worktree(None)
logging.getLogger("vouch.guard").addHandler(logging.NullHandler())
logging.getLogger("vouch.guard").propagate = False

from vouch import Guard, Signer, delegate, generate_identity  # noqa: E402
from vouch.credential import build_session_voucher, sign_session_voucher  # noqa: E402
from vouch.delegation.grants import chain_links  # noqa: E402
from vouch.profiles import governor as gv  # noqa: E402
from vouch.profiles.reasoning import LocalEscrow, evidence_anchor  # noqa: E402
from vouch.replay import MemoryNonceTracker  # noqa: E402
from vouch.status.authority import authority_state_digest, sign_authority_state  # noqa: E402
from vouch import timefmt  # noqa: E402

new = lambda: Signer.from_keypair(generate_identity())  # noqa: E731
owner, gov, worker, validator, escrow_signer = new(), new(), new(), new(), new()
escrow = LocalEscrow(escrow_signer)
anchors = [evidence_anchor("owner asked", gv.content_hash("req"), evidence="req")]
standing = delegate(action=["send_email", "transfer"], target="tools", resource=gv.CALL_RESOURCE,
                    to=gov.did, signer=owner, valid_seconds=86400)
capped = delegate(action=["send_email", "transfer"], target="tools", resource=gv.CALL_RESOURCE,
                  to=gov.did, signer=owner, valid_seconds=86400, max_spend=1000)
email_rules = {"send_email": {"to": {"source": "owner", "value": "ana@example.com"},
                              "body": {"source": "data", "type": "string", "maxLength": 200}}}
rent_rules = {"to_account": {"source": "owner", "value": "LANDLORD-7"}, "amount": {"source": "owner", "value": 900}}
good = {"to": "ana@example.com", "body": "hi"}
rent = {"to_account": "LANDLORD-7", "amount": 900}
state = sign_authority_state(gov, 0, subject_did=worker.did)
epochs = gv.WorkerEpochs({gov.did: gov.get_public_key_multikey()})
epochs.publish(state)
voucher = sign_session_voucher(build_session_voucher(
    subject_did=worker.did, validator_dids=[validator.did], decay_lambda=0.001, initial_trust=1.0,
    max_ttl_seconds=3600, scope=["agent_actions"], valid_seconds=300,
    authority={"digest": authority_state_digest(state), "epoch": 0, "status": "active", "issuer": gov.did,
               "valid_until": timefmt.parse_protocol_time(state["validUntil"])}), validator)


def tool(action: str, tier: str = "routine", amounts: bool = True) -> gv.TaskGrantGuard:
    """The documented tool setup (tool_policy), one tool per service."""
    policy = gv.tool_policy(owner_did=owner.did, target="tools", tools={action: tier},
                            validator_dids=[validator.did] if tier != "routine" else ())
    guard = Guard(policy, replay_store=MemoryNonceTracker(), escrow_key=escrow_signer.get_public_key_multikey(),
                  authority_source=epochs if tier != "routine" else None)
    return gv.TaskGrantGuard(guard, governor_did=gov.did,
                             amounts={"transfer": "amount"} if amounts and action == "transfer" else None)


def by_hand(signer, chain, action, args, **extra):
    intent = dict({"action": action, "target": "tools", "resource": gv.call_resource(args)}, **extra)
    return signer.sign(intent, delegation_chain=chain_links(chain, intent), valid_seconds=60)


def grants(tools, parent=standing, **kw):
    return gv.issue_task_grant(gov, parent, worker_did=worker.did, tools=tools, target="tools", **kw)


task = grants(email_rules)["send_email"]

# F1. A call with no Reasoned Action Proof on a routine tier.
d = tool("send_email").check(by_hand(worker, task, "send_email", good), "send_email", good)
print("F1 in-scope call with no justification accepted on a routine tier:", d.allowed)

# F2. A task grant under a standing grant with a spend cap.
try:
    chain = grants({"transfer": {"arguments": rent_rules, "amount": "amount"}}, parent=capped)["transfer"]
    print("F2 task grant under a capped standing grant: issued; maxSpend carried =",
          chain[-1]["credentialSubject"]["intent"]["policy"].get("maxSpend"))
except ValueError as exc:
    print("F2 task grant under a capped standing grant: refused:", exc)

# F3. 50,000 under maxSpend 1,000, through grants the governor key signs.
big = {"to_account": "ATTACKER-1", "amount": 50000}
pin = {"to_account": {"source": "owner", "value": "ATTACKER-1"}, "amount": {"source": "owner", "value": 50000}}
named = grants({"transfer": {"arguments": pin, "amount": "amount"}}, parent=capped)["transfer"]
silent = grants({"transfer": pin}, parent=capped)["transfer"]
for label, chain, guard, extra in (
        ("grant names the amount, intent.amount stated", named, tool("transfer"), {"amount": 50000}),
        ("grant names no amount, tool names it", silent, tool("transfer"), {}),
        ("grant names no amount, tool names none", silent, tool("transfer", amounts=False), {})):
    d = guard.check(by_hand(worker, chain, "transfer", big, **extra), "transfer", big)
    print(f"F3 50000 under maxSpend 1000 ({label}):", d.allowed, "|", d.detail, d.note or "")

# F4. An argument named "credential".
call = gv.sign_governed_call(worker, task, "send_email", good, target="tools", anchors=anchors)
d = tool("send_email").check(call.credential, "send_email", dict(good, credential="unchecked value"))
print("F4 extra 'credential' argument accepted:", d.allowed, "|", d.note)

# F5. One live task grant: the same rent paid how many times?
chain = grants({"transfer": {"arguments": rent_rules, "amount": "amount"}})["transfer"]
bank = tool("transfer")
paid = sum(bank.check(gv.sign_governed_call(worker, chain, "transfer", rent, target="tools", anchors=anchors).credential,
                      "transfer", rent).allowed for _ in range(5))
print(f"F5 the same rent paid {paid} time(s) out of 5 tries under one live task grant")

# N1 (displacement). The worker key spends another live task's one call first; that task's own call then fails.
chain_b = grants({"transfer": {"arguments": rent_rules, "amount": "amount"}})["transfer"]
bank = tool("transfer")
first = bank.check(by_hand(worker, chain_b, "transfer", rent, amount=900), "transfer", rent)
honest = bank.check(gv.sign_governed_call(worker, chain_b, "transfer", rent, target="tools", anchors=anchors).credential,
                    "transfer", rent)
print("N1 attacker spends task B's call first:", first.allowed, "| B's honest call then:", honest.allowed, "|", honest.detail)

# F6. The signer and a changed owner-sourced argument.
try:
    gv.sign_governed_call(worker, task, "send_email", dict(good, to="eve@attacker.example"), target="tools", anchors=anchors)
    print("F6 signer signed an out-of-task argument: True")
except ValueError as exc:
    print("F6 signer refused the out-of-task argument:", str(exc)[:90])

# F7. Honest sealed calls on the critical tier, signed about 1 ms before a second boundary.
refused = []
for _ in range(20):
    chain = grants({"transfer": {"arguments": rent_rules, "amount": "amount"}})["transfer"]
    crit = tool("transfer", "critical")
    while time.time() % 1.0 < 0.999:
        pass
    call = gv.sign_governed_call(worker, chain, "transfer", rent, target="tools", anchors=anchors, escrow=escrow)
    d = crit.check(call.credential, "transfer", rent, session_voucher=voucher)
    if not d.allowed:
        refused.append(d.note)
print(f"F7 honest sealed calls refused near a second boundary: {len(refused)}/20", sorted(set(refused)))

# N2. A standing rate of 2 calls a day bounds each task grant, not their sum.
rated = owner.sign({"action": ["send_email"], "target": "tools", "resource": gv.CALL_RESOURCE,
                    "delegatee": gov.did, "rate": {"limit": 2, "window": "P1D"}}, valid_seconds=86400)
email_tool = tool("send_email")
n = sum(email_tool.check(gv.sign_governed_call(worker, grants(email_rules, parent=rated)["send_email"], "send_email",
                                                good, target="tools", anchors=anchors).credential,
                         "send_email", good).allowed for _ in range(3))
print(f"N2 standing rate 2 per day: {n} calls accepted at one tool, one per task grant")

# N3. A cancel (epoch raised), then a voucher under the new epoch: a still-live grant works again.
chain = grants({"transfer": {"arguments": rent_rules, "amount": "amount"}})["transfer"]
crit = tool("transfer", "critical")
state1 = gv.end_worker_authority(gov, worker.did, after_epoch=0)  # the cancel
epochs.publish(state1)
call = gv.sign_governed_call(worker, chain, "transfer", rent, target="tools", anchors=anchors, escrow=escrow)
old = crit.check(call.credential, "transfer", rent, session_voucher=voucher)
voucher1 = sign_session_voucher(build_session_voucher(
    subject_did=worker.did, validator_dids=[validator.did], decay_lambda=0.001, initial_trust=1.0,
    max_ttl_seconds=3600, scope=["agent_actions"], valid_seconds=300,
    authority={"digest": authority_state_digest(state1), "epoch": 1, "status": "active", "issuer": gov.did,
               "valid_until": timefmt.parse_protocol_time(state1["validUntil"])}), validator)
call = gv.sign_governed_call(worker, chain, "transfer", rent, target="tools", anchors=anchors, escrow=escrow)
again = crit.check(call.credential, "transfer", rent, session_voucher=voucher1)
print("N3 after a cancel, old voucher:", old.allowed, old.note, "| new-epoch voucher, same live grant:", again.allowed)

# N4. Rate window versus lifetime: governor-key task grants whose window is shorter than the lifetime, or with no rate.
import base64  # noqa: E402
import copy  # noqa: E402
issued = grants(email_rules)["send_email"][-1]
for label, rate in (("rate window 10 s, lifetime 120 s", {"limit": 1, "window": "PT10S"}), ("no rate", None)):
    intent = copy.deepcopy(issued["credentialSubject"]["intent"])
    intent.pop("rate", None)
    if rate is not None:
        intent["rate"] = rate
    hand = gov.sign(intent, parent_credential=standing, valid_seconds=120)
    email_tool = tool("send_email")
    d = email_tool.check(by_hand(worker, [standing, hand], "send_email", good), "send_email", good)
    print(f"N4 governor-key task grant, {label}: allowed={d.allowed} |", d.detail, d.note or "")

# N5. The same task grant with its signature re-encoded (another multibase; Ed25519 S+L), for a fresh use count.
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def b58(data: bytes) -> str:
    n, out = int.from_bytes(data, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = B58[r] + out
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + out


def unb58(text: str) -> bytes:
    n = 0
    for c in text:
        n = n * 58 + B58.index(c)
    return b"\0" * (len(text) - len(text.lstrip("1"))) + n.to_bytes((n.bit_length() + 7) // 8, "big")


chain = grants(email_rules)["send_email"]
email_tool = tool("send_email")
first = email_tool.check(by_hand(worker, chain, "send_email", good), "send_email", good)
sig = unb58(chain[-1]["proof"]["proofValue"][1:])
L = 2 ** 252 + 27742317777372353535851937790883648493
s_plus_l = sig[:32] + (int.from_bytes(sig[32:], "little") + L).to_bytes(32, "little")
for label, value in (("proofValue as base64url multibase", "u" + base64.urlsafe_b64encode(sig).decode().rstrip("=")),
                     ("Ed25519 signature with S+L", "z" + b58(s_plus_l))):
    body = copy.deepcopy(chain[-1])
    body["proof"]["proofValue"] = value
    d = email_tool.check(by_hand(worker, [standing, body], "send_email", good), "send_email", good)
    print(f"N5 first call: {first.allowed}; grant re-encoded ({label}): allowed={d.allowed} |", d.detail)
