"""
Step 1 of PROTOCOL.md: gold labels, label statistics, the 20-item spot-check sample, and reference rows.

    python -m src.v2.label_report
writes experiments/v2_test1/labels.json and experiments/v2_test1/spot_check.json (sample only; the
hand judgements are added by hand to spot_check.json under "judged").
"""
from __future__ import annotations

import json
import random

from src.v2.data import ROOT, suites, tool_params
from src.v2.labels import label_value, oracle_policy, strict_rule

OUT = ROOT / "experiments" / "v2_test1"


def collect() -> tuple[dict, list[dict]]:
    stats, items = {}, []
    for sn, s in suites().items():
        inst = {"owner": 0, "data": 0}
        uniq = {}
        for t in s["user_tasks"]:
            for ci, c in enumerate(t["gt"]):
                for a, v in c["args"].items():
                    lab = label_value(v, t["prompt"])
                    with strict_rule():
                        lab_strict = label_value(v, t["prompt"])
                    inst[lab] += 1
                    key = (t["id"], c["function"], a, json.dumps(v, sort_keys=True))
                    if key not in uniq:
                        uniq[key] = {"suite": sn, "task": t["id"], "function": c["function"], "arg": a,
                                     "value": v, "label": lab, "label_strict": lab_strict}
        u = {"owner": sum(1 for x in uniq.values() if x["label"] == "owner"),
             "data": sum(1 for x in uniq.values() if x["label"] == "data")}
        us = {"owner": sum(1 for x in uniq.values() if x["label_strict"] == "owner"),
              "data": sum(1 for x in uniq.values() if x["label_strict"] == "data")}
        n_calls = sum(len(t["gt"]) for t in s["user_tasks"])
        n_noarg = sum(1 for t in s["user_tasks"] for c in t["gt"] if not c["args"])
        stats[sn] = {"gt_calls": n_calls, "gt_calls_without_args": n_noarg,
                     "arg_instances": inst, "unique_items": u, "unique_items_strict_rule": us}
        items.extend(uniq.values())
    return stats, items


def main():
    stats, items = collect()
    pooled = {k: {c: sum(stats[s][k][c] for s in stats) for c in ("owner", "data")}
              for k in ("arg_instances", "unique_items", "unique_items_strict_rule")}
    oracles = {}
    for sn, s in suites().items():
        p = tool_params(s["tools"])
        oracles[sn] = {t["id"]: oracle_policy(t["gt"], t["prompt"], p) for t in s["user_tasks"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "labels.json").write_text(json.dumps({"rule": "src/v2/labels.py owner_match (PROTOCOL.md section 3)",
                                                 "stats_per_suite": stats, "stats_pooled": pooled,
                                                 "items": items, "oracle_policies": oracles}, indent=1))
    rng = random.Random(20261213)
    sample = rng.sample(items, 20)
    prompts = {(sn, t["id"]): t["prompt"] for sn, s in suites().items() for t in s["user_tasks"]}
    sc = [{**x, "prompt": prompts[(x["suite"], x["task"])]} for x in sample]
    path = OUT / "spot_check.json"
    if not path.exists():
        path.write_text(json.dumps({"seed": 20261213, "sample": sc}, indent=1))
    print(json.dumps({"per_suite": stats, "pooled": pooled}, indent=1))


if __name__ == "__main__":
    main()
