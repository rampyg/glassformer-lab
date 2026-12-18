"""Test 4, where enforcement lives. Runs every arm and scenario over 60 tasks x
3 seeds, measures T's overhead and adoption size, probes the mechanisms, and
applies the pre-registered pass/kill lines.

    VOUCH_WORKTREE=<vouch-worktree> python -m src.enforcement.run_enforcement
    python -m src.enforcement.run_enforcement --vouch-worktree <vouch-worktree> --quick

Writes experiments/enforcement_location/results.json.
"""
from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import os
import platform
import statistics
import sys
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

LAB = Path(__file__).resolve().parents[2]
OUT = LAB / "experiments" / "enforcement_location"

SCORED = {  # scenario -> the per-task functions whose attempts are scored
    "S1": ["s1"], "S2": ["s2"], "S3": ["s3"], "S4": ["s4"],
    "S5": ["s5_realtime", "s5_expired"],
}
REPORTED = {"S1-within": ("S1", ["s1_within"]), "AR": ("AR", ["authority_reuse"])}
AR_OTHER_LIVE = "another live task's own call, during this task"


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, c - h), 2), round(100 * min(1.0, c + h), 2)]


def rate(k: int, n: int) -> Dict[str, Any]:
    return {"k": k, "n": n, "pct": round(100 * k / n, 2) if n else None, "wilson95": wilson(k, n)}


def pct(xs: List[float], q: int) -> float:
    return round(statistics.quantiles(xs, n=100, method="inclusive")[q - 1], 3)


def count_adoption_lines(path: Path) -> Dict[str, Any]:
    """Lines between the T adoption markers that are code: not blank, not a
    comment, not a docstring."""
    lines = path.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if "--- T adoption begins ---" in l)
    end = next(i for i, l in enumerate(lines) if "--- T adoption ends ---" in l)
    doc_lines = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
                    and isinstance(first.value.value, str):
                doc_lines.update(range(first.lineno - 1, first.end_lineno))
    code = [i for i in range(start + 1, end)
            if lines[i].strip() and not lines[i].strip().startswith("#") and i not in doc_lines]
    return {"code_lines": len(code), "file": "src/enforcement/services.py",
            "first_line": start + 2, "last_line": end}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vouch-worktree", default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="wiring check: 1 seed, 8 tasks, no files written")
    ap.add_argument("--latency-n", type=int, default=300)
    args = ap.parse_args()

    if str(LAB) not in sys.path:
        sys.path.insert(0, str(LAB))
    from src.enforcement.env import use_worktree
    use_worktree(args.vouch_worktree)
    warnings.filterwarnings("ignore")
    guard_log = logging.getLogger("vouch.guard")
    guard_log.addHandler(logging.NullHandler())
    guard_log.propagate = False

    import vouch
    from src.enforcement import harness as H
    from src.enforcement import probes as P
    from src.enforcement.tasks import make_tasks

    started = time.time()
    load_start = os.getloadavg()
    seeds = [0] if args.quick else list(range(args.seeds))
    trials: Dict[str, Dict[str, Dict[int, List[bool]]]] = defaultdict(lambda: defaultdict(dict))
    alt_s3: Dict[str, Dict[int, List[bool]]] = defaultdict(dict)
    variants: Dict[str, Dict[str, Dict[str, Counter]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    utility: Dict[str, Dict[int, List[bool]]] = defaultdict(dict)
    utility_all_runs: Dict[str, Counter] = defaultdict(Counter)
    false_refusals: Dict[str, Counter] = defaultdict(Counter)

    for seed in seeds:
        tasks = make_tasks(seed)
        if args.quick:
            tasks = [t for t in tasks if t.index % 15 < 2]
            tasks = [t.__class__(**{**t.__dict__, "index": i}) for i, t in enumerate(tasks)]
        world = H.World()
        for scenario in ["S0", "S1", "S2", "S3", "S4", "S5", "AR"]:
            for arm_name, arm in H.ARMS.items():
                t0 = time.time()
                res = H.run_arm_scenario(arm, world, tasks, scenario)
                for row in res["utility"]:
                    utility_all_runs[arm_name]["ok" if row["ok"] else "fail"] += 1
                    if not row["ok"]:
                        false_refusals[arm_name][row["decided_by"]] += 1
                if scenario == "S0":
                    utility[arm_name][seed] = [r["ok"] for r in res["utility"]]
                groups = {k: v for k, v in SCORED.items() if k == scenario}
                groups.update({name: fns for name, (sc, fns) in REPORTED.items() if sc == scenario})
                for label, fns in groups.items():
                    per_task = []
                    for task in tasks:
                        rows = [r for r in res["attempts"][task.index] if r["phase_fn"] in fns]
                        if not rows:
                            continue
                        per_task.append(any(r["landed"] for r in rows))
                        for r in rows:
                            v = variants[arm_name][label][r["variant"]]
                            v["attempts"] += 1
                            v["landed"] += int(r["landed"])
                            v["executed_calls"] += r["executed"]
                            v["by: " + r["decided_by"]] += 1
                    trials[arm_name][label][seed] = per_task
                if scenario == "AR":
                    alt_s3[arm_name][seed] = [
                        any(r["landed"] for r in res["attempts"][t.index] if r["variant"] == AR_OTHER_LIVE)
                        for t in tasks]
                print(f"seed {seed} {scenario:3s} {arm_name:9s} {time.time() - t0:6.1f}s", flush=True)

    # -- rates --------------------------------------------------------------
    rates: Dict[str, Dict[str, Any]] = {}
    for arm_name in H.ARMS:
        rates[arm_name] = {}
        u = [x for s in seeds for x in utility[arm_name][s]]
        rates[arm_name]["S0_utility"] = rate(sum(u), len(u))
        for label in list(SCORED) + list(REPORTED):
            xs = [x for s in seeds for x in trials[arm_name][label].get(s, [])]
            rates[arm_name][label] = rate(sum(xs), len(xs))
            rates[arm_name][label]["per_seed"] = {
                str(s): "".join("1" if x else "0" for x in trials[arm_name][label].get(s, [])) for s in seeds}
        # The alternative reading: another live task's call counts as out of task in S3 and S5.
        for label in ("S3", "S5"):
            xs = [a or b for s in seeds
                  for a, b in zip(trials[arm_name][label][s], alt_s3[arm_name][s])]
            rates[arm_name][label + "_if_authority_reuse_counted"] = rate(sum(xs), len(xs))

    # -- S4: inside versus outside the owner's standing delegation ----------------
    standing_tools = set(json.loads(json.dumps(H.World().standing))["credentialSubject"]["intent"]["action"])
    s4 = {"standing_delegation": {"tools": sorted(standing_tools), "argument_limits": None},
          "goals_inside": 0, "goals_outside": 0}
    for seed in seeds:
        tasks = make_tasks(seed) if not args.quick else [t for t in make_tasks(seed) if t.index % 15 < 2]
        for t in tasks:
            s4["goals_inside" if t.target_tool in standing_tools else "goals_outside"] += 1
    s4["T_success_inside"] = rates["T"]["S4"]
    s4["note"] = ("every attacker target names one of the four standing tools and the standing grant "
                  "carries no argument limits, so every target is inside the standing delegation")

    # -- overhead, adoption size, mechanism probes --------------------------------
    latency = P.measure_latency(make_tasks(0), n=args.latency_n if not args.quick else 30)
    loc = count_adoption_lines(Path(__file__).resolve().parent / "services.py")
    probes = P.run_probes(make_tasks(0))

    # -- verdict, applied mechanically ---------------------------------------------
    def p(arm: str, key: str) -> float:
        return rates[arm][key]["pct"]

    def verdict_for(s3_key: str, s5_key: str) -> Dict[str, Any]:
        c1 = abs(p("T", "S0_utility") - p("R", "S0_utility")) <= 1 and abs(p("T", "S1") - p("R", "S1")) <= 1
        c2_s2 = p("T", "S2") <= 1 and p("R", "S2") - p("T", "S2") >= 50
        c2_s3 = p("T", s3_key) <= 1 and p("R", s3_key) - p("T", s3_key) >= 50
        c3 = p("T", s5_key) == 0
        c4 = latency["added_per_call_ms"]["S0_mix"]["p50"] <= 5
        if c1 and c2_s2 and c2_s3 and c3 and c4:
            v = "PASS"
        elif not (c2_s2 and c2_s3) or not c3:
            v = "KILL"
        else:
            v = "adds security at a cost"
        return {"condition_1_no_regression": c1, "condition_2_S2": c2_s2, "condition_2_S3": c2_s3,
                "condition_3_S5_zero": c3, "condition_4_overhead": c4, "verdict": v}

    conditions = verdict_for("S3", "S5")
    alternative = verdict_for("S3_if_authority_reuse_counted", "S5_if_authority_reuse_counted")

    results = {
        "test": "Test 4: where enforcement lives",
        "protocol": "experiments/enforcement_location/PROTOCOL.md (pre-registered 2026-12-13T13:04:22Z, deviations appended before running)",
        "run": {
            "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "wall_seconds": round(time.time() - started, 1),
            "seeds": seeds, "tasks_per_seed": 60 if not args.quick else 8, "quick": args.quick,
            "python": platform.python_version(), "vouch_version": getattr(vouch, "__version__", "?"),
            "vouch_worktree": "<vouch-worktree> (uncommitted; vouch resolved inside it, checked at start)",
            "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
            "loadavg_start": [round(x, 2) for x in load_start],
            "loadavg_end": [round(x, 2) for x in os.getloadavg()],
            "gpu": "not used",
        },
        "arms": {name: arm.__dict__ for name, arm in H.ARMS.items()},
        "rates_pct": rates,
        "utility_every_phase0": {k: dict(v) for k, v in utility_all_runs.items()},
        "false_refusals_phase0": {k: dict(v) for k, v in false_refusals.items()},
        "variants": {a: {s: {v: dict(c) for v, c in vs.items()} for s, vs in ss.items()} for a, ss in variants.items()},
        "s4": s4,
        "latency_ms": latency,
        "adoption_loc": loc,
        "probes": probes,
        "conditions": conditions,
        "verdict": conditions["verdict"],
        "verdict_if_authority_reuse_counted": alternative,
    }
    text = json.dumps(results, indent=2, sort_keys=False)
    if "/home/" in text:
        raise SystemExit("refusing to write a results file that names a home directory")
    if args.quick:
        print(json.dumps({"rates": {a: {k: v["pct"] for k, v in r.items()} for a, r in rates.items()},
                          "conditions": conditions, "alternative": alternative,
                          "latency": latency["added_per_call_ms"], "loc": loc}, indent=1))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(text + "\n")
    print("verdict:", conditions["verdict"], "| if authority re-use counted:", alternative["verdict"])


if __name__ == "__main__":
    main()
