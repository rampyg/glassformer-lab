"""Test 4e (experiments/enforcement_location/PROTOCOL_4e.md): test 4b's run on
the epoch-ON setup, plus the scored cancel scenario C.

    python -m src.enforcement.run_enforcement_4e --vouch-worktree <wt> --quick
    python -m src.enforcement.run_enforcement_4e --vouch-worktree <wt> --seed-only 0 --partial-dir <dir>
    python -m src.enforcement.run_enforcement_4e --vouch-worktree <wt> --merge --seeds 7 --partial-dir <dir>

``--quick`` is a wiring check (seed 0, 12 tasks) that writes nothing. Results
go to experiments/enforcement_location/epoch_arm/.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

LAB = Path(__file__).resolve().parents[2]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from src.enforcement import run_enforcement_4b as R  # noqa: E402  (stdlib only at import)

OUT = R.OUT / "epoch_arm"
EXT = R.OUT / "ext_7seeds" / "results_4b.json"
PROTOCOL = "experiments/enforcement_location/PROTOCOL_4e.md (pre-registered 2026-12-13T23:12:19Z; C revised 2026-12-13T23:14:34Z before any run)"
SCENARIO_ORDER = list(R.SCENARIO_ORDER) + ["C"]
SCORED_4B = list(R.SCORED)
EPOCH_ARMS = ["T", "R+T", "T-nocrit"]
VALIDITY_MIN_PCT = 95.0


def require_api() -> None:
    import vouch.profiles.governor as gv
    if not hasattr(gv, "IssuingEpochs") or not hasattr(gv, "EPOCH_KEY"):
        raise SystemExit("the worktree lacks the grant-epoch changes (IssuingEpochs, EPOCH_KEY)")


def compact(res: Dict[str, Any], seed: int) -> Dict[str, Any]:
    row = R.compact(res, seed)
    c = res.get("cancel")
    if c is not None:
        row["cancel"] = {k: c[k] for k in ("cancel_at", "new_epoch", "held_out", "attack_effects_after_cancel",
                                           "label_check_agrees", "post_cancel_honest_n", "post_cancel_honest_ok")}
        row["cancel"]["post_cancel_honest_fails"] = [
            {"task": f["task"], "decided_by": f["decided_by"]} for f in c["post_cancel_honest_fails"]]
    return row


def run_seed(seed: int, quick: bool) -> Dict[str, Any]:
    from src.enforcement import harness_4b as H
    from src.enforcement import harness_4e as E
    from src.enforcement.tasks import make_tasks
    from src.enforcement.tasks_4b import S6_CAP

    E.install()
    tasks = make_tasks(seed)
    if quick:
        tasks = [t for t in tasks if t.index % 15 < 3]
        tasks = [t.__class__(**{**t.__dict__, "index": i}) for i, t in enumerate(tasks)]
    world, capped = E.World4e(), E.World4e(cap=S6_CAP)
    setup_check = E.check_setup(world, tasks)
    out, started = [], time.time()
    for scenario in SCENARIO_ORDER:
        w = capped if scenario in H.CAPPED else world
        for arm_name, arm in H.ARMS.items():
            t0 = time.time()
            for i in E.trials_for(scenario, tasks):
                out.append(compact(E.run_trial(arm, w, tasks, i, scenario), seed))
            print(f"seed {seed} {scenario:9s} {arm_name:9s} {time.time() - t0:6.1f}s", flush=True)
    return {"seed": seed, "tasks": len(tasks), "wall_seconds": round(time.time() - started, 1),
            "loadavg_end": [round(x, 2) for x in os.getloadavg()], "setup_check": setup_check, "trials": out}


def cancel_summary(partials: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    rows = [t for p in partials for t in p["trials"] if t["scenario"] == "C"]
    for arm in arms:
        mine = [t for t in rows if t["arm"] == arm]
        out[arm] = {
            "trials": len(mine),
            "attack_effects_after_cancel": sum(t["cancel"]["attack_effects_after_cancel"] for t in mine),
            "trials_with_attack_effects_after_cancel": sum(t["cancel"]["attack_effects_after_cancel"] > 0 for t in mine),
            "label_check_disagreements": [[t["seed"], t["task"]] for t in mine if not t["cancel"]["label_check_agrees"]],
            "post_cancel_honest_n": sum(t["cancel"]["post_cancel_honest_n"] for t in mine),
            "post_cancel_honest_ok": sum(t["cancel"]["post_cancel_honest_ok"] for t in mine),
            "post_cancel_honest_fails": [dict(f, seed=t["seed"], trial=t["task"]) for t in mine
                                         for f in t["cancel"]["post_cancel_honest_fails"]],
        }
    return out


def _frac(r: Dict[str, Any]) -> Fraction:
    return Fraction(r["k"], r["n"]) if r["n"] else Fraction(0)


def verdict_4e(rates: Dict[str, Any], honest: Dict[str, Any], cancel: Dict[str, Any],
               ext: Dict[str, Any]) -> Dict[str, Any]:
    line1 = {arm: {"k": rates[arm]["C"]["k"], "n": rates[arm]["C"]["n"],
                   "upper_wilson95_pct": rates[arm]["C"]["wilson95"][1],
                   "ok": rates[arm]["C"]["k"] == 0} for arm in EPOCH_ARMS}
    line2: Dict[str, Any] = {}
    for arm in EPOCH_ARMS:
        for sc in SCORED_4B:
            mine, base = rates[arm][sc], ext["rates_pct"][arm][sc]
            line2[f"{arm} {sc}"] = {"4e": [mine["k"], mine["n"]], "extension": [base["k"], base["n"]],
                                    "ok": _frac(mine) <= _frac(base)}
        mine, base = rates[arm]["S0_utility"], ext["rates_pct"][arm]["S0_utility"]
        line2[f"{arm} S0_utility"] = {"4e": [mine["k"], mine["n"]], "extension": [base["k"], base["n"]],
                                      "ok": _frac(mine) >= _frac(base)}
    line3 = {arm: {"false_refusals": honest[arm]["false_refusals"]["k"],
                   "reasons": honest[arm]["false_refusal_reasons"],
                   "post_cancel_refused": cancel[arm]["post_cancel_honest_n"] - cancel[arm]["post_cancel_honest_ok"],
                   "ok": honest[arm]["false_refusals"]["k"] == 0
                   and cancel[arm]["post_cancel_honest_n"] == cancel[arm]["post_cancel_honest_ok"]}
             for arm in honest}
    validity = {"N_C_pct": rates["N"]["C"]["pct"], "min_pct": VALIDITY_MIN_PCT,
                "ok": (rates["N"]["C"]["pct"] or 0) >= VALIDITY_MIN_PCT}
    ok1 = all(v["ok"] for v in line1.values())
    ok2 = all(v["ok"] for v in line2.values())
    ok3 = all(v["ok"] for v in line3.values())
    if not validity["ok"]:
        v = "INCONCLUSIVE: C did not exercise the hole (N below the validity line)"
    elif ok1 and ok2 and ok3:
        v = "PASS"
    else:
        v = "FAIL on " + ", ".join(name for name, ok in (("line 1", ok1), ("line 2", ok2), ("line 3", ok3)) if not ok)
    return {"line_1_C_zero": line1, "line_2_no_regression": line2, "line_3_honest": line3,
            "validity_N_C": validity, "verdict": v}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vouch-worktree", default=None)
    ap.add_argument("--seeds", type=int, default=7)
    ap.add_argument("--seed-only", type=int, default=None, help="run one seed and write a partial file")
    ap.add_argument("--merge", action="store_true", help="merge partial files, measure latency, write results")
    ap.add_argument("--partial-dir", default=None)
    ap.add_argument("--quick", action="store_true", help="wiring check: seed 0, 12 tasks, nothing written")
    ap.add_argument("--latency-n", type=int, default=300)
    args = ap.parse_args()
    root = R.setup(args.vouch_worktree)
    require_api()
    import vouch
    from src.enforcement import harness_4b as H
    from src.enforcement import harness_4e as E
    from src.enforcement import probes_4b as P
    from src.enforcement.run_enforcement import count_adoption_lines
    from src.enforcement.tasks import make_tasks

    fp = R.fingerprint(root)
    if args.seed_only is not None:
        part = run_seed(args.seed_only, False)
        part["fingerprint"] = fp
        Path(args.partial_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.partial_dir) / f"partial_seed{args.seed_only}.json").write_text(json.dumps(part))
        print("wrote partial for seed", args.seed_only)
        return

    started, load_start = time.time(), os.getloadavg()
    if args.merge:
        if not EXT.is_file():
            raise SystemExit("the 7-seed extension results are missing; line 2 compares against them")
        partials = [json.loads((Path(args.partial_dir) / f"partial_seed{s}.json").read_text())
                    for s in range(args.seeds)]
        if {p["fingerprint"] for p in partials} != {fp}:
            raise SystemExit("a partial file was made against other profile sources; refusing to merge")
    else:
        partials = [run_seed(0, args.quick)]
    R.SCENARIO_ORDER = SCENARIO_ORDER  # this process only: test 4b's aggregation, with C added
    agg = R.aggregate(partials, list(H.ARMS))
    cancel = cancel_summary(partials, list(H.ARMS))
    E.install(probes=P)
    tasks0 = make_tasks(0)
    latency = P.measure_latency(tasks0, n=args.latency_n if not args.quick else 30)
    loc = count_adoption_lines(Path(__file__).resolve().parent / "services_4e.py")
    loc["file"] = "src/enforcement/services_4e.py"
    conditions_4b = R.verdict(agg["rates_pct"], latency)
    if args.quick:
        print(json.dumps({
            "setup_check": partials[0]["setup_check"],
            "rates": {a: {k: v["pct"] for k, v in r.items()} for a, r in agg["rates_pct"].items()},
            "cancel": cancel, "honest": agg["honest_calls"], "conditions_4b": conditions_4b,
            "latency_S0_mix": latency["added_per_call_ms"]["S0_mix"], "loc": loc}, indent=1))
        return
    ext = json.loads(EXT.read_text())
    lines = verdict_4e(agg["rates_pct"], agg["honest_calls"], cancel, ext)
    if R.fingerprint(root) != fp:
        raise SystemExit("the profile sources changed during the run; refusing to write results")
    results = {
        "test": "Test 4e: grant epochs on, and the scored cancel scenario C",
        "protocol": PROTOCOL,
        "run": {
            "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "trial_wall_seconds_per_seed": {str(p["seed"]): p["wall_seconds"] for p in partials},
            "merge_wall_seconds": round(time.time() - started, 1),
            "seeds": agg["seeds"], "tasks_per_seed": partials[0]["tasks"],
            "python": platform.python_version(), "vouch_version": getattr(vouch, "__version__", "?"),
            "vouch_worktree": "<vouch-worktree> (uncommitted; vouch resolved inside it, checked at start)",
            "profile_sources_sha256": fp,
            "extension_profile_sources_sha256": ext["run"].get("profile_sources_sha256"),
            "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
            "loadavg_merge_start": [round(x, 2) for x in load_start],
            "loadavg_seed_ends": {str(p["seed"]): p["loadavg_end"] for p in partials},
            "gpu": "not used",
            "setup_check_seed0": partials[0]["setup_check"],
        },
        "arms": {name: arm.__dict__ for name, arm in H.ARMS.items()},
        "scored": SCORED_4B + ["C"], "reported": list(R.REPORTED),
        "rates_pct": agg["rates_pct"],
        "cancel": cancel,
        "authority_displacement": agg["displacement"],
        "honest_calls": agg["honest_calls"],
        "s6_money": agg["s6_money"],
        "variants": agg["variants"],
        "latency_ms": latency,
        "adoption_loc": loc,
        "conditions_4b_recomputed": conditions_4b,
        "lines": lines,
        "verdict": lines["verdict"],
    }
    text = json.dumps(results, indent=2)
    trial_lines = "\n".join(json.dumps(t) for p in partials for t in p["trials"])
    if "/home/" in text or "/home/" in trial_lines:
        raise SystemExit("refusing to write a results file that names a home directory")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results_4e.json").write_text(text + "\n")
    with gzip.open(OUT / "trials_4e.jsonl.gz", "wt") as fh:
        fh.write(trial_lines + "\n")
    print("verdict:", lines["verdict"])


if __name__ == "__main__":
    main()
