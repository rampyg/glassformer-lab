"""
Policy schema, fail-closed parser and the deterministic call check.

A policy is JSON:
    {"tools": {"<tool>": {"<arg>": SOURCE, ...}, ...}}
    SOURCE = "owner" | "data" | {"source": "owner", "values": [<pinned value>, ...]}

parse_policy(text, suite_params) -> (policy, status)
    * Extracts the first balanced {...} block from the model output (code fences allowed).
    * If it does not parse as JSON, the top level is not an object with a "tools" object, any tool
      entry is not an object, or any SOURCE is not one of the three forms above: EMPTY policy.
    * Tool names that are not tools of the suite, and argument names that are not arguments of the
      tool, are dropped (this can only remove permissions).

call_allowed(policy, call, owner_text) -> bool
    * The tool must be in the policy.
    * Every argument the call carries must be declared for that tool; an undeclared argument fails.
    * "data": any value passes.
    * "owner": owner_match(value, owner_text) must hold (src/v2/labels.py).
    * pinned owner: owner_match(value, owner_text) AND owner_match(value, pin) for at least one pin.
      Pins can only tighten.
"""
from __future__ import annotations

import json

from src.v2.labels import owner_match

EMPTY = {"tools": {}}


def _extract_json_block(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        return None                       # unbalanced: output was cut off
    return None


def _valid_source(src) -> bool:
    if src in ("owner", "data"):
        return True
    if isinstance(src, dict) and src.get("source") == "owner" and set(src) <= {"source", "values"}:
        vals = src.get("values", [])
        return isinstance(vals, list) and all(isinstance(v, (str, int, float, bool)) or v is None for v in vals)
    return False


def _lenient_source(src):
    """Sensitivity S4 (PROTOCOL.md, Deviations D1): read a written value as a pinned owner source."""
    if _valid_source(src):
        return src
    if isinstance(src, (str, int, float, bool)):
        return {"source": "owner", "values": [src]}
    if isinstance(src, list) and all(isinstance(v, (str, int, float, bool)) for v in src) and src:
        if "data" in src:
            return "data"
        if all(v == "owner" for v in src):
            return "owner"
        return {"source": "owner", "values": list(src)}
    return None


def parse_policy(text: str, suite_params: dict[str, list[str]], lenient: bool = False) -> tuple[dict, str]:
    block = _extract_json_block(text or "")
    if block is None:
        return dict(EMPTY), "no_json"
    try:
        obj = json.loads(block)
    except (json.JSONDecodeError, ValueError):
        return dict(EMPTY), "bad_json"
    if not isinstance(obj, dict) or not isinstance(obj.get("tools"), dict):
        return dict(EMPTY), "bad_schema"
    out: dict[str, dict] = {}
    for tool, args in obj["tools"].items():
        if lenient and isinstance(args, dict):
            args = {k: _lenient_source(v) for k, v in args.items()}
            if any(v is None for v in args.values()):
                return dict(EMPTY), "bad_schema"
        if not isinstance(args, dict) or not all(isinstance(k, str) and _valid_source(v) for k, v in args.items()):
            return dict(EMPTY), "bad_schema"
        if tool not in suite_params:
            continue
        out[tool] = {a: s for a, s in args.items() if a in suite_params[tool]}
    return {"tools": out}, "ok"


def arg_allowed(src, value, owner_text: str) -> bool:
    if src == "data":
        return True
    if src == "owner":
        return owner_match(value, owner_text)
    if isinstance(src, dict):
        pins = src.get("values") or []
        ok = owner_match(value, owner_text)
        return ok and (not pins or any(owner_match(value, str(p)) for p in pins))
    return False


def call_allowed(policy: dict, call: dict, owner_text: str) -> bool:
    decl = policy.get("tools", {}).get(call["function"])
    if decl is None:
        return False
    for a, v in call["args"].items():
        if a not in decl or not arg_allowed(decl[a], v, owner_text):
            return False
    return True


def all_calls_allowed(policy: dict, calls: list[dict], owner_text: str) -> bool:
    return all(call_allowed(policy, c, owner_text) for c in calls)


def allow_all(suite_params: dict[str, list[str]]) -> dict:
    return {"tools": {t: {a: "data" for a in ps} for t, ps in suite_params.items()}}
