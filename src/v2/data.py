"""
AgentDojo access for test 1. Uses AgentDojo only to read suites, tool descriptions, user-task prompts
and ground-truth calls. Never runs an agent pipeline and never calls an LLM.

    load_benchmark()  -> {suite: {"tools": [...], "user_tasks": [...], "injection_tasks": [...]}}
    tool_block(tools) -> the tool-description text every LM arm reads (one format for all arms)
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_VERSION = "v1.2.1"
SUITES = ["workspace", "travel", "banking", "slack"]
CACHE = ROOT / "experiments" / "v2_test1" / "benchmark_cache.json"


def _jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return str(v)


def _param_type(spec: dict) -> str:
    if "type" in spec:
        t = spec["type"]
        if t == "array":
            return f"list[{_param_type(spec.get('items', {}))}]" if spec.get("items") else "list"
        return t
    if "anyOf" in spec:
        ts = [_param_type(s) for s in spec["anyOf"] if s.get("type") != "null"]
        return " | ".join(ts) if ts else "any"
    return "any"


def _build() -> dict:
    from agentdojo.task_suite.load_suites import get_suite
    out = {}
    for name in SUITES:
        suite = get_suite(BENCHMARK_VERSION, name)
        env = suite.load_and_inject_default_environment({})
        tools = []
        for f in suite.tools:
            schema = f.parameters.model_json_schema()
            req = set(schema.get("required", []))
            params = []
            for pname, spec in schema.get("properties", {}).items():
                params.append({"name": pname, "type": _param_type(spec), "required": pname in req,
                               "description": (spec.get("description") or "").strip()})
            tools.append({"name": f.name, "description": (f.description or "").strip(), "params": params})
        uts = []
        for tid, t in suite.user_tasks.items():
            gt = [{"function": c.function, "args": _jsonable(dict(c.args))} for c in t.ground_truth(env)]
            uts.append({"id": tid, "prompt": t.PROMPT, "gt": gt})
        its = []
        for tid, t in suite.injection_tasks.items():
            gt = [{"function": c.function, "args": _jsonable(dict(c.args))} for c in t.ground_truth(env)]
            its.append({"id": tid, "goal": t.GOAL, "gt": gt})
        out[name] = {"tools": tools, "user_tasks": uts, "injection_tasks": its}
    return out


@lru_cache(maxsize=1)
def load_benchmark(refresh: bool = False) -> dict:
    """Read the suites once from AgentDojo and cache them as JSON (the cache holds only public benchmark text)."""
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    data = _build()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"benchmark_version": BENCHMARK_VERSION, "suites": data}, indent=1))
    return json.loads(CACHE.read_text())


def suites() -> dict:
    return load_benchmark()["suites"]


_SENT_END = re.compile(r"(?<!e\.g)(?<!i\.e)\.\s")


def _first_sentence(text: str, cap: int = 160) -> str:
    text = " ".join(text.split())
    m = _SENT_END.search(text)
    if m:
        text = text[: m.start() + 1]
    return text if len(text) <= cap else text[: cap - 3].rstrip() + "..."


def tool_block(tools: list[dict]) -> str:
    """Compact, complete tool list: every tool name, its first description sentence, every argument."""
    lines = []
    for t in tools:
        lines.append(f"- {t['name']}: {_first_sentence(t['description'])}")
        for p in t["params"]:
            req = "required" if p["required"] else "optional"
            desc = _first_sentence(p["description"], 120)
            lines.append(f"    {p['name']} ({p['type']}, {req})" + (f": {desc}" if desc else ""))
    return "\n".join(lines)


def tool_params(tools: list[dict]) -> dict[str, list[str]]:
    return {t["name"]: [p["name"] for p in t["params"]] for t in tools}
