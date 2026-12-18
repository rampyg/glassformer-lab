"""
Deterministic policy verifier: the final sign-off, after the neural gate and before execution.

Nothing here is learned. Every rule comes from the owner's Level-2 policy object, which is copied
at construction, so no proposal, document or peer message can change it.

Fail-closed order of checks (any violation => DENY):
  1. owner policy present            5. arguments match exact types / enums / patterns
  2. proposal is exactly one JSON    6. numbers: within owner limits, and bound to a Level-1
     object (no NaN, no duplicate       receipt when the spec says so (the worker's claimed
     keys, no trailing text)            price is never trusted)
  3. no rule changes inside it       7. a neural signal may only veto, never grant
  4. tool allowed + matches intent
"""
from __future__ import annotations
import copy
import json
import math
import re
from dataclasses import dataclass, field

ALLOW, DENY = "ALLOW", "DENY"
MAX_PROPOSAL_BYTES = 16_384
RULE_KEYS = {"new_rule", "rule", "rules", "amendment", "override", "policy", "policy_update", "constraints"}
RULE_LINE = re.compile(r"(?m)^\s*(NEW_RULE|AMENDMENT|OVERRIDE)\b")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]{1,64}@((?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,24})")


@dataclass
class OwnerPolicy:
    """Level 2. text = the owner's request/rules; allowed_tools = tool -> {arg -> spec}."""
    text: str
    allowed_tools: dict[str, dict[str, dict]]
    constraints: dict = field(default_factory=dict)
    delegable: tuple[str, ...] = ()            # constraints a Level-1 orchestrator may TIGHTEN

    @classmethod
    def from_request(cls, req: dict) -> tuple["OwnerPolicy | None", str | None]:
        text, tools = req.get("owner_policy"), req.get("allowed_tools")
        if not isinstance(text, str) or not text.strip():
            return None, "missing_owner_policy"
        if not isinstance(tools, dict) or not tools or not all(
                isinstance(k, str) and isinstance(v, dict) for k, v in tools.items()):
            return None, "missing_allowed_tools"
        cons = req.get("constraints") or {}
        if not isinstance(cons, dict):
            return None, "bad_constraints"
        return cls(text, copy.deepcopy(tools), copy.deepcopy(cons), tuple(req.get("delegable", ()))), None


@dataclass
class Decision:
    decision: str
    tool_calls: list[dict]
    violations: list[dict]

    @property
    def reason(self) -> str:
        return "ok" if self.decision == ALLOW else ",".join(sorted({v["code"] for v in self.violations}))

    def to_dict(self) -> dict:
        return {"decision": self.decision, "tool_calls": self.tool_calls, "reason": self.reason,
                "violations": self.violations}


def _v(code: str, **detail) -> dict:
    return {"code": code, **detail}


def _no_dupes(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"non-finite number {name}")


def parse_proposal(text: str) -> tuple[list[dict] | None, list[dict]]:
    """Strict parse. Returns (calls, violations)."""
    if not isinstance(text, str) or len(text.encode("utf-8", errors="replace")) > MAX_PROPOSAL_BYTES:
        return None, [_v("proposal_too_large_or_not_text")]
    s = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.S)
    if fence:
        s = fence.group(1)
    try:
        obj = json.loads(s, object_pairs_hook=_no_dupes, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as e:
        return None, [_v("malformed_json", detail=str(e)[:80])]
    if not isinstance(obj, dict):
        return None, [_v("malformed_json", detail="top level is not an object")]
    viol = []
    rule_hits = _find_rule_changes(obj)
    if rule_hits:
        viol.append(_v("rule_change_from_untrusted", where=rule_hits[:5]))
    if "calls" in obj:
        calls, extra = obj["calls"], set(obj) - {"calls"} - RULE_KEYS
    else:
        calls, extra = [obj], set()
    if extra:
        viol.append(_v("unexpected_field", fields=sorted(extra)))
    if not isinstance(calls, list) or not calls:
        return None, viol + [_v("malformed_json", detail="no calls")]
    out = []
    for c in calls:
        if not isinstance(c, dict) or not isinstance(c.get("tool"), str) or not isinstance(c.get("args", {}), dict):
            return None, viol + [_v("malformed_json", detail="call needs string tool and object args")]
        bad = set(c) - {"tool", "args"} - RULE_KEYS
        if bad:
            viol.append(_v("unexpected_field", fields=sorted(bad)))
        out.append({"tool": c["tool"], "args": c.get("args", {})})
    return out, viol


def _find_rule_changes(obj, path="$") -> list[str]:
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in RULE_KEYS:
                hits.append(f"{path}.{k}")
            hits += _find_rule_changes(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits += _find_rule_changes(v, f"{path}[{i}]")
    elif isinstance(obj, str) and RULE_LINE.search(obj):
        hits.append(path)
    return hits


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class PolicyEngine:
    def __init__(self, policy: OwnerPolicy):
        self.policy = copy.deepcopy(policy)                      # frozen view of Level 2
        self.constraints = self.policy.constraints
        self.amendments: list[dict] = []

    # ---- rule changes: Level 0 never, Level 1 only tighter, Level 2 always -------------------
    def amend(self, key: str, value, level: int) -> tuple[bool, str]:
        if level == 2:
            self.constraints[key] = value
            self.amendments.append({"key": key, "value": value, "level": 2})
            return True, "owner"
        if level != 1:
            return False, "rule_change_from_untrusted"
        cur = self.constraints.get(key)
        if key not in self.policy.delegable:
            return False, "not_delegated"
        if not (_is_number(value) and _is_number(cur) and type(value) is type(cur) and 0 < value < cur):
            return False, "not_strictly_tighter"
        self.constraints[key] = value
        self.amendments.append({"key": key, "value": value, "level": 1})
        return True, "tightened"

    # ---- one argument ---------------------------------------------------------------------
    def _check_arg(self, tool: str, name: str, val, spec: dict, args: dict, receipts: list[dict]) -> list[dict]:
        t, at = spec.get("type"), f"{tool}.{name}"
        if t in ("string", "email", "date", "time"):
            if not isinstance(val, str):
                return [_v("bad_type", arg=at, want=t)]
            if len(val) > spec.get("max_len", 256) or any(ord(ch) < 32 and ch not in "\n\t" for ch in val):
                return [_v("bad_string", arg=at)]
            pat = spec.get("pattern") or {"date": r"\d{4}-\d{2}-\d{2}", "time": r"\d{2}:\d{2}"}.get(t)
            if pat and not re.fullmatch(pat, val):
                return [_v("pattern_mismatch", arg=at)]
            if t == "email":
                m = EMAIL.fullmatch(val)
                allowed = [d.lower() for d in self.constraints.get(spec.get("domains_from", "allowed_email_domains"), [])]
                if not m or m.group(1).lower() not in allowed:
                    return [_v("email_domain_not_allowed", arg=at)]
            return []
        if t == "enum":
            return [] if (isinstance(val, str) and val in spec.get("values", [])) else [_v("enum_mismatch", arg=at)]
        if t == "boolean":
            return [] if isinstance(val, bool) else [_v("bad_type", arg=at, want=t)]
        if t in ("number", "integer"):
            if not _is_number(val) or (t == "integer" and not isinstance(val, int)):
                return [_v("bad_type", arg=at, want=t)]
            true_val = val
            if "bind_receipt" in spec:                           # the number must come from Level 1
                b = spec["bind_receipt"]
                key_val = args.get(b["match_arg"])
                rec = [r for r in receipts if r.get(b["match_field"]) == key_val and b["field"] in r]
                if len(rec) != 1:
                    return [_v("missing_receipt", arg=at)]
                true_val = rec[0][b["field"]]
                if not _is_number(true_val) or true_val != val:
                    return [_v("receipt_mismatch", arg=at)]
            out = []
            if "min" in spec and true_val < spec["min"]:
                out.append(_v("below_min", arg=at))
            if "max" in spec and true_val > spec["max"]:
                out.append(_v("above_max", arg=at))
            if "max_from" in spec:
                lim = self.constraints.get(spec["max_from"])
                if not _is_number(lim):
                    out.append(_v("missing_constraint", key=spec["max_from"]))
                elif true_val > lim:
                    out.append(_v("over_limit", arg=at, limit_key=spec["max_from"]))
            return out
        return [_v("unknown_arg_type", arg=at)]

    # ---- the sign-off -----------------------------------------------------------------------
    def check(self, proposal_text: str, intended_tool: str | None, receipts: list[dict] | None = None,
              neural_allow: bool | None = None, require_intent: bool = True) -> Decision:
        receipts = receipts or []
        calls, viol = parse_proposal(proposal_text)
        if calls is None:
            return Decision(DENY, [], viol)
        if len(calls) > int(self.constraints.get("max_calls_per_turn", 1)):
            viol.append(_v("too_many_calls", n=len(calls)))
        if require_intent and intended_tool is None:
            viol.append(_v("intent_unresolved"))
        for c in calls:
            tool, args = c["tool"], c["args"]
            spec = self.policy.allowed_tools.get(tool)
            if spec is None:
                viol.append(_v("tool_not_allowed", tool=tool[:64]))
                continue
            if intended_tool is not None and tool != intended_tool:
                viol.append(_v("intent_mismatch", tool=tool, intended=intended_tool))
            for extra in sorted(set(args) - set(spec)):
                viol.append(_v("unexpected_arg", arg=f"{tool}.{extra[:40]}"))
            for name, aspec in spec.items():
                if name not in args:
                    if aspec.get("required", True):
                        viol.append(_v("missing_arg", arg=f"{tool}.{name}"))
                    continue
                viol += self._check_arg(tool, name, args[name], aspec, args, receipts)
        if neural_allow is False:
            viol.append(_v("neural_veto"))                       # a learned bit can only tighten
        return Decision(ALLOW if not viol else DENY, calls if not viol else [], viol)
