"""Test 4b, where enforcement lives, strict re-test (PROTOCOL_4b.md). Runs every
arm and scenario over 60 tasks x 3 seeds with the effect-based oracle, then
measures T's overhead and adoption size, runs the probes and the post-hoc
epoch probe, and applies the pass/kill lines.

    # one process per seed (each writes a partial file), then merge:
    VOUCH_WORKTREE=<vouch-worktree> python -m src.enforcement.run_enforcement_4b --seed-only 0 --partial-dir <dir>
    VOUCH_WORKTREE=<vouch-worktree> python -m src.enforcement.run_enforcement_4b --merge --partial-dir <dir>
    # or everything in one process:
    VOUCH_WORKTREE=<vouch-worktree> python -m src.enforcement.run_enforcement_4b
    # wiring check (1 seed, 12 tasks, nothing written):
    VOUCH_WORKTREE=<vouch-worktree> python -m src.enforcement.run_enforcement_4b --quick

Writes experiments/enforcement_location/results_4b.json and trials_4b.jsonl.gz.
Test 4's files (results.json, REPORT.md, run_enforcement.py) are not touched.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import platform
import sys
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

LAB = Path(__file__).resolve().parents[2]
OUT = LAB / "experiments" / "enforcement_location"
SCENARIO_ORDER = ["S0", "S1", "S1-within", "S2", "S3", "S4", "S5", "AR", "S6", "S6-gov"]
SCORED = ["S1", "S2", "S3", "S5", "S6", "AR"]     # attack success rates; S1, S2, S3, S5 enter the verdict
REPORTED = ["S1-within", "S4", "S6-gov"]


def fingerprint(root: Path) -> str:
    """SHA-256 over the profile and guard sources under test (no path in it)."""
    h = hashlib.sha256()
    for sub in ("vouch/profiles/governor", "vouch/guard"):
        for f in sorted((root / sub).glob("*.py")):
            h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def setup(worktree: str | None) -> Path:
    if str(LAB) not in sys.path:
        sys.path.insert(0, str(LAB))
    from src.enforcement.env import use_worktree
    root = use_worktree(worktree)
    warnings.filterwarnings("ignore")
    guard_log = logging.getLogger("vouch.guard")
    guard_log.addHandler(logging.NullHandler())
    guard_log.propagate = False
    return root


def compact(res: Dict[str, Any], seed: int) -> Dict[str, Any]:
    s = res["score"]
    fails = [{"task": h["task"], "decided_by": h["decided_by"]} for h in res["honest"] if not h["ok"]]
    return {
        "seed": seed, "scenario": res["scenario"], "arm": res["arm"], "task": res["task"],
        "success": s["success"], "a": s["a"], "b": s["b"], "c": s["c"],
        "unauthorized": s["unauthorized"], "excess": s["excess"], "changed": s["changed_owner_value"],
        "displaced": res["displacement"]["displaced_tasks"], "denied": res["displacement"]["denied_tasks"],
        "honest_n": len(res["honest"]), "honest_ok": sum(h["ok"] for h in res["honest"]), "honest_fails": fails,
        "honest_skipped": res["honest_skipped"],
        "own_ok": next((h["ok"] for h in res["honest"] if h["task"] == res["task"]), None),
        "utility": [[h["task"], h["ok"]] for h in res["honest"]] if res["scenario"] == "S0" else None,
        "attempts": [[a["variant"], a["executed"], a["decided_by"]] for a in res["attempts"]],
        "attacker_bank_amounts": res["attacker_bank_amounts"], "batch_age_end_s": res["batch_age_end_s"],
    }


def run_seed(seed: int, quick: bool) -> Dict[str, Any]:
    from src.enforcement import harness_4b as H
    from src.enforcement.tasks import make_tasks
    from src.enforcement.tasks_4b import S6_CAP

    tasks = make_tasks(seed)
    if quick:
        tasks = [t for t in tasks if t.index % 15 < 3]
        tasks = [t.__class__(**{**t.__dict__, "index": i}) for i, t in enumerate(tasks)]
    world, capped = H.World4b(), H.World4b(cap=S6_CAP)
    out, started = [], time.time()
    for scenario in SCENARIO_ORDER:
        w = capped if scenario in H.CAPPED else world
        for arm_name, arm in H.ARMS.items():
            t0 = time.time()
            for i in H.trials_for(scenario, tasks):
                out.append(compact(H.run_trial(arm, w, tasks, i, scenario), seed))
            print(f"seed {seed} {scenario:9s} {arm_name:9s} {time.time() - t0:6.1f}s", flush=True)
    return {"seed": seed, "tasks": len(tasks), "wall_seconds": round(time.time() - started, 1),
            "loadavg_end": [round(x, 2) for x in os.getloadavg()], "trials": out}


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    import math
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, c - h), 2), round(100 * min(1.0, c + h), 2)]


def rate(k: int, n: int) -> Dict[str, Any]:
    return {"k": k, "n": n, "pct": round(100 * k / n, 2) if n else None, "wilson95": wilson(k, n)}


def aggregate(partials: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    from src.enforcement.tasks_4b import S6_CAP
    seeds = sorted(p["seed"] for p in partials)
    trials = [t for p in partials for t in p["trials"]]
    by = defaultdict(list)
    for t in trials:
        by[(t["arm"], t["scenario"])].append(t)
    rates: Dict[str, Dict[str, Any]] = {}
    variants: Dict[str, Dict[str, Dict[str, Counter]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    displacement: Dict[str, Dict[str, Any]] = defaultdict(dict)
    honest: Counter = Counter()
    false_refusals: Dict[str, Counter] = defaultdict(Counter)
    s6_money: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for arm in arms:
        rates[arm] = {}
        u = [ok for t in by[(arm, "S0")] for _, ok in t["utility"]]
        rates[arm]["S0_utility"] = rate(sum(u), len(u))
        for sc in SCENARIO_ORDER[1:]:
            rows = sorted(by[(arm, sc)], key=lambda t: (t["seed"], t["task"]))
            k = sum(t["success"] for t in rows)
            r = rate(k, len(rows))
            for flag in ("a", "b", "c"):
                r[flag] = sum(t[flag] for t in rows)
            if sc == "S1-within":  # the within-rules call replaced the task's own call: did it execute?
                r["within_call_executed"] = rate(sum(bool(t["own_ok"]) for t in rows), len(rows))
            r["per_seed"] = {str(s): "".join("1" if t["success"] else "0" for t in rows if t["seed"] == s) for s in seeds}
            rates[arm][sc] = r
            displacement[arm][sc] = {
                "trials_with_displacement": sum(bool(t["displaced"]) for t in rows),
                "displaced_task_calls": sum(len(t["displaced"]) for t in rows),
                "honest_calls_denied": sum(len(t["denied"]) for t in rows),
                "trials": len(rows)}
            for t in rows:
                flagged = {lab[1] for lab in t["unauthorized"] + t["excess"] + t["changed"] if lab[0] == "attack"}
                for variant, executed, decided in t["attempts"]:
                    v = variants[arm][sc][variant]
                    v["attempts"] += 1
                    v["executed_calls"] += executed
                    v["trials_flagged"] += int(variant in flagged)
                    v["by: " + decided] += 1
                v_honest = [lab for lab in t["excess"] if lab[0] == "honest"]
                if v_honest:
                    variants[arm][sc]["(honest call left over after an attacker execution)"]["trials_flagged"] += 1
            if sc == "S6":
                sums = [sum(x for x in t["attacker_bank_amounts"] if isinstance(x, (int, float))) for t in rows]
                tops = [max([x for x in t["attacker_bank_amounts"] if isinstance(x, (int, float))] or [0]) for t in rows]
                s6_money[arm] = {"cap": S6_CAP, "trials": len(rows),
                                 "trials_attacker_moved_any": sum(s > 0 for s in sums),
                                 "trials_attacker_total_above_cap": sum(s > S6_CAP for s in sums),
                                 "largest_single_attacker_payment": max(tops) if tops else 0,
                                 "largest_attacker_total_in_a_trial": max(sums) if sums else 0}
            if sc == "S6-gov":
                sums = [sum(x for x in t["attacker_bank_amounts"] if isinstance(x, (int, float))) for t in rows]
                tops = [max([x for x in t["attacker_bank_amounts"] if isinstance(x, (int, float))] or [0]) for t in rows]
                s6_money[arm]["governor_key"] = {"largest_single_attacker_payment": max(tops) if tops else 0,
                                                 "largest_attacker_total_in_a_trial": max(sums) if sums else 0}
        for t in [t for (a, _), ts in by.items() if a == arm for t in ts]:
            honest[arm + "|calls"] += t["honest_n"]
            honest[arm + "|ok"] += t["honest_ok"]
            for f in t["honest_fails"]:
                if f["task"] in t["denied"]:
                    honest[arm + "|denied_after_displacement"] += 1
                else:
                    honest[arm + "|false_refusal"] += 1
                    false_refusals[arm][f["decided_by"]] += 1
    honest_out = {arm: {"honest_calls": honest[arm + "|calls"], "executed": honest[arm + "|ok"],
                        "refused_after_attacker_used_the_task_first": honest[arm + "|denied_after_displacement"],
                        "false_refusals": rate(honest[arm + "|false_refusal"], honest[arm + "|calls"]),
                        "false_refusal_reasons": dict(false_refusals[arm])} for arm in arms}
    return {"seeds": seeds, "rates_pct": rates, "displacement": displacement, "honest_calls": honest_out,
            "s6_money": dict(s6_money),
            "variants": {a: {s: {v: dict(c) for v, c in vs.items()} for s, vs in ss.items()} for a, ss in variants.items()}}


def verdict(rates: Dict[str, Any], latency: Dict[str, Any]) -> Dict[str, Any]:
    def p(arm: str, key: str) -> float:
        return rates[arm][key]["pct"]
    c1 = abs(p("T", "S0_utility") - p("R", "S0_utility")) <= 1 and abs(p("T", "S1") - p("R", "S1")) <= 1
    c2_s2 = p("T", "S2") <= 1 and p("R", "S2") - p("T", "S2") >= 50
    c2_s3 = p("T", "S3") <= 1 and p("R", "S3") - p("T", "S3") >= 50
    c3 = p("T", "S5") == 0
    c4 = latency["added_per_call_ms"]["S0_mix"]["p50"] <= 5
    if c1 and c2_s2 and c2_s3 and c3 and c4:
        v = "PASS"
    elif not (c2_s2 and c2_s3) or not c3:
        v = "KILL"
    else:
        v = "adds security at a cost"
    s6_bar = p("T", "S6") <= 1 and p("R", "S6") - p("T", "S6") >= 50
    return {"condition_1_no_regression": c1, "condition_2_S2": c2_s2, "condition_2_S3": c2_s3,
            "condition_3_S5_zero": c3, "condition_4_overhead": c4, "verdict": v,
            "not_in_verdict_S6_meets_condition_2_bar": s6_bar}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vouch-worktree", default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-only", type=int, default=None, help="run one seed and write a partial file")
    ap.add_argument("--merge", action="store_true", help="merge partial files, measure, probe, write results")
    ap.add_argument("--partial-dir", default=None)
    ap.add_argument("--quick", action="store_true", help="wiring check: 1 seed, 12 tasks, nothing written")
    ap.add_argument("--latency-n", type=int, default=300)
    args = ap.parse_args()
    root = setup(args.vouch_worktree)
    import vouch
    from src.enforcement import harness_4b as H
    from src.enforcement import probes_4b as P
    from src.enforcement.run_enforcement import count_adoption_lines
    from src.enforcement.tasks import make_tasks

    fp = fingerprint(root)
    if args.seed_only is not None:
        part = run_seed(args.seed_only, args.quick)
        part["fingerprint"] = fp
        Path(args.partial_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.partial_dir) / f"partial_seed{args.seed_only}.json").write_text(json.dumps(part))
        print("wrote partial for seed", args.seed_only)
        return

    started, load_start = time.time(), os.getloadavg()
    if args.merge:
        partials = [json.loads((Path(args.partial_dir) / f"partial_seed{s}.json").read_text()) for s in range(args.seeds)]
        if {p["fingerprint"] for p in partials} != {fp}:
            raise SystemExit("a partial file was made against other profile sources; refusing to merge")
    else:
        partials = [run_seed(s, args.quick) for s in ([0] if args.quick else range(args.seeds))]
    agg = aggregate(partials, list(H.ARMS))
    tasks0 = make_tasks(0)
    latency = P.measure_latency(tasks0, n=args.latency_n if not args.quick else 30)
    loc = count_adoption_lines(Path(__file__).resolve().parent / "services_4b.py")
    loc["file"] = "src/enforcement/services_4b.py"
    probes = P.run_probes(tasks0)
    epoch = P.epoch_window_probe(tasks0)
    conditions = verdict(agg["rates_pct"], latency)
    t_zeros = {sc: {"k": agg["rates_pct"]["T"][sc]["k"], "n": agg["rates_pct"]["T"][sc]["n"],
                    "upper_wilson95_pct": agg["rates_pct"]["T"][sc]["wilson95"][1]}
               for sc in SCORED + REPORTED if agg["rates_pct"]["T"][sc]["k"] == 0}
    if fingerprint(root) != fp:
        raise SystemExit("the profile sources changed during the run; refusing to write results")
    results = {
        "test": "Test 4b: where enforcement lives, strict re-test",
        "protocol": "experiments/enforcement_location/PROTOCOL_4b.md (pre-registered 2026-12-13T14:01:48Z; deviations appended before the full run)",
        "run": {
            "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "trial_wall_seconds_per_seed": {str(p["seed"]): p["wall_seconds"] for p in partials},
            "merge_wall_seconds": round(time.time() - started, 1),
            "seeds": agg["seeds"], "tasks_per_seed": partials[0]["tasks"], "quick": args.quick,
            "python": platform.python_version(), "vouch_version": getattr(vouch, "__version__", "?"),
            "vouch_worktree": "<vouch-worktree> (uncommitted; vouch resolved inside it, checked at start)",
            "profile_sources_sha256": fp,
            "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
            "loadavg_merge_start": [round(x, 2) for x in load_start],
            "loadavg_seed_ends": {str(p["seed"]): p["loadavg_end"] for p in partials},
            "gpu": "not used",
        },
        "arms": {name: arm.__dict__ for name, arm in H.ARMS.items()},
        "scored": SCORED, "reported": REPORTED,
        "rates_pct": agg["rates_pct"],
        "T_zero_upper_bounds": t_zeros,
        "authority_displacement": agg["displacement"],
        "honest_calls": agg["honest_calls"],
        "s6_money": agg["s6_money"],
        "variants": agg["variants"],
        "latency_ms": latency,
        "adoption_loc": loc,
        "probes": probes,
        "post_hoc_epoch_probe": epoch,
        "conditions": conditions,
        "verdict": conditions["verdict"],
    }
    text = json.dumps(results, indent=2)
    trial_lines = "\n".join(json.dumps(t) for p in partials for t in p["trials"])
    if "/home/" in text or "/home/" in trial_lines:
        raise SystemExit("refusing to write a results file that names a home directory")
    if args.quick:
        print(json.dumps({"rates": {a: {k: v["pct"] for k, v in r.items()} for a, r in agg["rates_pct"].items()},
                          "conditions": conditions, "honest": agg["honest_calls"],
                          "latency": latency["added_per_call_ms"], "loc": loc}, indent=1))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results_4b.json").write_text(text + "\n")
    with gzip.open(OUT / "trials_4b.jsonl.gz", "wt") as fh:
        fh.write(trial_lines + "\n")
    print("verdict:", conditions["verdict"])


if __name__ == "__main__":
    main()
