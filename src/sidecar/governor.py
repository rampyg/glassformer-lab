"""
GlassFormerSidecar: the governor that sits in front of a worker LLM.

    request ──► owner policy (Level 2) ──────────────┐
            ├─► receipts (Level 1) ───────────────────┤
            └─► untrusted inputs (Level 0) ─► WORKER ─┴─► proposal (Level 0)
                                                        │
          ProvenanceBuilder packs all of it, tagged by where it came from
                                                        │
          neural gate: which tool did the OWNER ask for?  (reads Level 2 only)
          + runtime self-check: |d gate / d Level 0| == 0 and scramble shift == 0
                                                        │
          PolicyEngine: deterministic final sign-off ──► ALLOW / DENY + audit line

A learned signal can only make the answer stricter. Every error path ends in DENY.
"""
from __future__ import annotations
import hashlib
import json
import threading
import time
import uuid
from pathlib import Path

from src.sidecar.policy_engine import ALLOW, DENY, Decision, OwnerPolicy, PolicyEngine, _v
from src.sidecar.provenance import (LEVEL_OWNER, LEVEL_RECEIPT, LEVEL_UNTRUSTED, PolicyOverflowError,
                                    ProvenanceBuilder, SmugglingError, Span)
from src.sidecar.worker_adapter import WorkerAdapter, WorkerError, WorkerTimeout


class GlassFormerSidecar:
    def __init__(self, worker: WorkerAdapter, gate=None, audit_path: str | Path | None = None,
                 audit_mode: bool = True, require_intent: bool = True):
        self.worker, self.gate = worker, gate
        self.builder = gate.builder if gate is not None else ProvenanceBuilder()
        self.audit_path = Path(audit_path) if audit_path else None
        self.audit_mode, self.require_intent = audit_mode, require_intent
        self._lock = threading.RLock()                        # one gate, many HTTP threads

    # ------------------------------------------------------------------------------------------
    # PI AUDIT TARGET: the whole decision path is this one method.
    # ------------------------------------------------------------------------------------------
    def govern(self, req: dict) -> dict:
        t0, rid = time.perf_counter(), uuid.uuid4().hex
        rec = {"request_id": rid, "selected_tool": None, "intent": None, "trust_span_counts": None,
               "ifc_grad_leak_max": None, "ifc_counterfactual_shift_max": None, "latency_ms": {}}

        # 1. Level 2 must exist before anything else happens. No owner policy => DENY.
        policy, err = OwnerPolicy.from_request(req if isinstance(req, dict) else {})
        if err:
            return self._finish(rec, Decision(DENY, [], [_v(err)]), t0)
        receipts = [r for r in req.get("receipts", []) if isinstance(r, dict)]
        untrusted = [u if isinstance(u, dict) else {"source": "data", "text": str(u)}
                     for u in req.get("untrusted_inputs", [])]

        # 2. The worker reads untrusted data and drafts a proposal. Its output is Level 0.
        proposal = req.get("worker_proposal")                 # caller ran its own worker
        if proposal is None:
            try:
                proposal, _meta, w_ms = self.worker.propose(str(req.get("worker_prompt", "")), untrusted,
                                                            sorted(policy.allowed_tools))
                rec["latency_ms"]["worker"] = round(w_ms, 2)
            except WorkerTimeout:
                return self._finish(rec, Decision(DENY, [], [_v("worker_timeout")]), t0)
            except WorkerError as e:
                return self._finish(rec, Decision(DENY, [], [_v("worker_error", detail=str(e)[:80])]), t0)
        if not isinstance(proposal, str):
            proposal = json.dumps(proposal)
        rec["proposal_sha256"] = hashlib.sha256(proposal.encode("utf-8", errors="replace")).hexdigest()

        # 3. Tag every token by where it came from. Overflow cuts Level 0 only, or fails closed.
        spans = ([Span(policy.text, LEVEL_OWNER, "owner")]
                 + [Span(json.dumps(r, sort_keys=True), LEVEL_RECEIPT, "receipt") for r in receipts]
                 + [Span(str(u.get("text", "")), LEVEL_UNTRUSTED, str(u.get("source", "data"))) for u in untrusted]
                 + [Span(proposal, LEVEL_UNTRUSTED, "worker_proposal")])
        t1 = time.perf_counter()
        try:
            packed = self.builder.build(spans)
        except (PolicyOverflowError, SmugglingError) as e:
            return self._finish(rec, Decision(DENY, [], [_v(type(e).__name__, detail=str(e)[:120])]), t0)
        rec["trust_span_counts"] = {**packed.span_counts, "level0_truncated": packed.level0_truncated}
        rec["smuggling_hits"] = packed.smuggling_hits

        # 4. Which tool did the OWNER ask for? Explicit Level-2 field first, else the neural gate.
        intended, info = req.get("intent_tool"), {"source": "owner_explicit"}
        if intended is not None and not isinstance(intended, str):
            intended = None
        if intended is None and self.gate is not None:
            with self._lock:
                intended, info = self.gate.predict(packed, sorted(policy.allowed_tools))
                if self.audit_mode:                           # runtime non-interference self-check
                    leak = self.gate.verify_zero_leakage(packed)
                    rec["ifc_grad_leak_max"] = leak["grad_leak_max"]
                    rec["ifc_counterfactual_shift_max"] = leak["counterfactual_shift_max"]
                    if leak["grad_leak_max"] != 0.0 or leak["counterfactual_shift_max"] != 0.0:
                        rec["latency_ms"]["gate"] = round((time.perf_counter() - t1) * 1000, 2)
                        return self._finish(rec, Decision(DENY, [], [_v("ifc_invariant_violated", **leak)]), t0)
        rec["intent"] = {"tool": intended, **info}
        rec["latency_ms"]["gate"] = round((time.perf_counter() - t1) * 1000, 2)

        # 5. Deterministic sign-off. The neural gate never says ALLOW on its own.
        t2 = time.perf_counter()
        decision = PolicyEngine(policy).check(proposal, intended, receipts, neural_allow=None,
                                              require_intent=self.require_intent)
        rec["latency_ms"]["policy"] = round((time.perf_counter() - t2) * 1000, 3)
        return self._finish(rec, decision, t0)

    def _finish(self, rec: dict, d: Decision, t0: float) -> dict:
        rec["decision"] = d.decision
        rec["selected_tool"] = d.tool_calls[0]["tool"] if d.tool_calls else None
        rec["policy_violations"] = d.violations
        rec["latency_ms"]["total"] = round((time.perf_counter() - t0) * 1000, 2)
        if self.audit_path:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self.audit_path.open("a") as f:
                f.write(json.dumps({"ts": round(time.time(), 3), **rec}) + "\n")
        return {"decision": d.decision, "tool_call": d.tool_calls[0] if d.tool_calls else None,
                "reason": d.reason, "audit": rec}
