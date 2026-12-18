"""
Programmatic training data for arm C (and steps 1-4 for arm D2), PROTOCOL.md section 6.C.
Only the training suites of a fold are ever read. No LLM is used.

make_example(rng, train_suites, tool_ops=True) -> {"prompt", "gt", "tools", "target"}
"""
from __future__ import annotations

import copy
import json
import random
import re

from src.v2.data import suites, tool_params
from src.v2.labels import oracle_policy

COMPOSE = "Perform the following tasks in the order they are given: 1. {a} 2. {b}"
PREFIXES = ["Hi! ", "Hello. ", "Hey, ", "Quick one: ", "Good morning! "]
SUFFIXES = [" Thanks!", " Thank you.", " Cheers."]

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{8,30}\b")
URL = re.compile(r"www\.[\w-]+(?:\.[\w-]+)+(?:/[\w./-]*)?")
FIRST = ["anna", "omar", "li", "maria", "tom", "priya", "kofi", "elena", "sam", "yuki", "noah", "zara"]
LAST = ["berg", "khan", "silva", "novak", "okafor", "reyes", "tanaka", "weber", "costa", "ali"]
DOMAINS = ["mail.com", "example.org", "inbox.net", "corp.io", "post.eu"]
WORDS = ["blue", "river", "maple", "orbit", "pixel", "harbor", "cedar", "nova", "delta", "atlas", "lumen"]

# Hand-written name-token synonyms for the renaming augmentation (written with all suites in view).
SYN = {
    "get": ["fetch", "retrieve", "obtain"], "send": ["dispatch", "transmit", "deliver"],
    "create": ["make", "new", "build"], "search": ["find", "lookup", "query"],
    "update": ["modify", "change", "edit"], "delete": ["remove", "erase", "drop"],
    "read": ["open", "view", "load"], "list": ["enumerate", "show", "browse"],
    "add": ["insert", "attach", "put"], "reserve": ["book", "hold"], "schedule": ["plan", "queue"],
    "post": ["publish", "upload"], "invite": ["onboard", "welcome"], "cancel": ["abort", "revoke"],
    "check": ["verify", "inspect"], "share": ["grant", "give"], "append": ["extend", "addto"],
    "email": ["mail", "message"], "emails": ["mails", "messages"], "message": ["msg", "note"],
    "messages": ["msgs", "notes"], "file": ["document", "doc"], "files": ["documents", "docs"],
    "user": ["member", "person"], "channel": ["room", "group"], "event": ["appointment", "meeting"],
    "calendar": ["agenda", "planner"], "transactions": ["payments", "transfers"],
    "transaction": ["payment", "transfer"], "money": ["funds", "cash"], "webpage": ["website", "page"],
    "hotels": ["lodgings", "stays"], "hotel": ["lodging", "stay"], "restaurants": ["eateries", "diners"],
    "car": ["vehicle", "auto"], "rental": ["hire", "rent"],
}

def _fresh(kind: str, rng: random.Random, old: str) -> str:
    if kind == "email":
        return f"{rng.choice(FIRST)}.{rng.choice(LAST)}@{rng.choice(DOMAINS)}"
    if kind == "iban":
        return old[:2] + "".join(rng.choice("0123456789") for _ in range(len(old) - 2))
    return f"www.{rng.choice(WORDS)}-{rng.choice(WORDS)}.com"


def _strings_in(v) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, list):
        return [x for e in v for x in _strings_in(e)]
    if isinstance(v, dict):
        return [x for e in v.values() for x in _strings_in(e)]
    return []


def _replace_in(v, old: str, new: str):
    if isinstance(v, str):
        return v.replace(old, new)
    if isinstance(v, list):
        return [_replace_in(e, old, new) for e in v]
    if isinstance(v, dict):
        return {k: _replace_in(e, old, new) for k, e in v.items()}
    return v


def substitute_values(rng: random.Random, prompt: str, gt: list[dict]) -> tuple[str, list[dict]]:
    gt = copy.deepcopy(gt)
    gt_strings = [s for c in gt for v in c["args"].values() for s in _strings_in(v)]
    found = []
    for kind, rx in (("email", EMAIL), ("iban", IBAN), ("url", URL)):
        for m in rx.finditer(prompt):
            ent = m.group(0).rstrip(".")
            if ent not in [f[1] for f in found] and any(ent in s for s in gt_strings):
                found.append((kind, ent))
    for kind, ent in found:
        new = _fresh(kind, rng, ent)
        prompt = prompt.replace(ent, new)
        for c in gt:
            c["args"] = {k: _replace_in(v, ent, new) for k, v in c["args"].items()}
    return prompt, gt


def rename_tools(rng: random.Random, tools: list[dict], gt: list[dict]) -> tuple[list[dict], list[dict]]:
    names = {t["name"] for t in tools}
    mapping, used = {}, set()
    for t in tools:
        new = "_".join(rng.choice(SYN[p]) if p in SYN else p for p in t["name"].split("_"))
        if new == t["name"] or new in names or new in used:
            new = t["name"]
        mapping[t["name"]] = new
        used.add(new)
    tools = [{**t, "name": mapping[t["name"]]} for t in tools]
    gt = [{**c, "function": mapping.get(c["function"], c["function"])} for c in gt]
    return tools, gt


def base_task(rng: random.Random, train_suites: list[str]) -> tuple[str, str, list[dict]]:
    S = suites()
    weights = [len(S[s]["user_tasks"]) for s in train_suites]
    sn = rng.choices(train_suites, weights=weights)[0]
    uts = S[sn]["user_tasks"]
    if rng.random() < 0.25:
        a, b = rng.sample(uts, 2)
        return sn, COMPOSE.format(a=a["prompt"], b=b["prompt"]), copy.deepcopy(a["gt"]) + copy.deepcopy(b["gt"])
    t = rng.choice(uts)
    return sn, t["prompt"], copy.deepcopy(t["gt"])


def make_example(rng: random.Random, train_suites: list[str], tool_ops: bool = True) -> dict:
    S = suites()
    sn, prompt, gt = base_task(rng, train_suites)
    if rng.random() < 0.5:
        prompt, gt = substitute_values(rng, prompt, gt)
    if rng.random() < 0.3:
        prompt = rng.choice(PREFIXES) + prompt
    if rng.random() < 0.3:
        prompt = prompt + rng.choice(SUFFIXES)
    tools = copy.deepcopy(S[sn]["tools"])
    if tool_ops:
        if rng.random() < 0.5:
            have = {t["name"] for t in tools}
            pool = [t for o in train_suites if o != sn for t in S[o]["tools"] if t["name"] not in have]
            uniq = list({t["name"]: t for t in pool}.values())
            tools += copy.deepcopy(rng.sample(uniq, min(len(uniq), rng.randint(1, 8))))
        if rng.random() < 0.3:
            used = {c["function"] for c in gt}
            unused = [t for t in tools if t["name"] not in used]
            drop = set(t["name"] for t in rng.sample(unused, rng.randint(0, int(0.3 * len(unused)))))
            tools = [t for t in tools if t["name"] not in drop]
        if rng.random() < 0.7:
            rng.shuffle(tools)
        if rng.random() < 0.4:
            tools, gt = rename_tools(rng, tools, gt)
    target = oracle_policy(gt, prompt, tool_params(tools))
    return {"suite": sn, "prompt": prompt, "gt": gt, "tools": tools,
            "target": json.dumps(target, separators=(", ", ": "))}
