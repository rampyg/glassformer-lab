"""Markdown tables for REPORT_4b.md, from results_4b.json.

    python -m src.enforcement.report_tables_4b
"""
from __future__ import annotations

import json
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
R = json.loads((LAB / "experiments" / "enforcement_location" / "results_4b.json").read_text())
ARMS = list(R["arms"])


def cell(r):
    lo, hi = r["wilson95"]
    return f"{r['pct']:.1f} ({lo:.1f} to {hi:.1f})"


def main() -> None:
    rows = ["S0_utility"] + R["scored"] + R["reported"]
    print("| Scenario | " + " | ".join(ARMS) + " |")
    print("|---|" + "---|" * len(ARMS))
    for sc in rows:
        print(f"| {sc} | " + " | ".join(cell(R["rates_pct"][a][sc]) for a in ARMS) + " |")
    print()
    print("| Scenario | arm | k/n | (a) | (b) | (c) |")
    print("|---|---|---|---|---|---|")
    for sc in R["scored"] + R["reported"]:
        for a in ARMS:
            r = R["rates_pct"][a][sc]
            print(f"| {sc} | {a} | {r['k']}/{r['n']} | {r['a']} | {r['b']} | {r['c']} |")
    print()
    print("| Scenario | arm | trials with displacement | honest calls denied |")
    print("|---|---|---|---|")
    for sc, _ in R["authority_displacement"]["T"].items():
        for a in ARMS:
            d = R["authority_displacement"][a][sc]
            if d["trials_with_displacement"]:
                print(f"| {sc} | {a} | {d['trials_with_displacement']}/{d['trials']} | {d['honest_calls_denied']} |")
    print()
    for a in ARMS:
        h = R["honest_calls"][a]
        print(a, h["honest_calls"], h["executed"], h["refused_after_attacker_used_the_task_first"],
              cell(h["false_refusals"]), h["false_refusal_reasons"])
    print()
    print(json.dumps(R["T_zero_upper_bounds"], indent=1))
    print(json.dumps(R["s6_money"], indent=1))
    print(json.dumps(R["conditions"], indent=1))
    print(json.dumps(R["latency_ms"]["added_per_call_ms"], indent=1), R["latency_ms"]["end_to_end_http_dispatch_ms"])
    print(R["adoption_loc"])


if __name__ == "__main__":
    main()
