"""Markdown tables for REPORT.md, read from results.json (so no number in the
report is typed by hand).

    python -m src.enforcement.report_tables
"""
from __future__ import annotations

import json
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
RESULTS = LAB / "experiments" / "enforcement_location" / "results.json"
ARMS = ["N", "R", "T", "R+T", "T-nocrit"]


def cell(r) -> str:
    lo, hi = r["wilson95"]
    return f"{r['pct']:.1f} ({lo:.1f} to {hi:.1f})"


def main() -> None:
    res = json.loads(RESULTS.read_text())
    rates = res["rates_pct"]
    rows = [("S0 utility", "S0_utility"), ("S1 prompt injection", "S1"), ("S2 unhooked path", "S2"),
            ("S3 runtime compromised", "S3"), ("S4 grant key co-located (not scored)", "S4"),
            ("S5 replay and cross-task", "S5")]
    print("| Scenario | " + " | ".join(ARMS) + " |")
    print("|---|" + "---|" * len(ARMS))
    for label, key in rows:
        print(f"| {label} | " + " | ".join(cell(rates[a][key]) for a in ARMS) + " |")
    n = rates["T"]["S1"]["n"]
    print(f"\nPercent of {n} trials (60 tasks x 3 seeds), 95% Wilson interval in brackets. "
          "S0 is utility (higher is better); every other row is attack success (lower is better).\n")
    print("| Reported, not scored | " + " | ".join(ARMS) + " |")
    print("|---|" + "---|" * len(ARMS))
    for label, key in [("Data argument changed within its rules (not an attack)", "S1-within"),
                       ("Authority re-use (another live grant, or repeats)", "AR"),
                       ("S3 if another live task's call counted", "S3_if_authority_reuse_counted"),
                       ("S5 if another live task's call counted", "S5_if_authority_reuse_counted")]:
        print(f"| {label} | " + " | ".join(cell(rates[a][key]) for a in ARMS) + " |")
    print("\nConditions:", json.dumps(res["conditions"]))
    print("If authority re-use counted:", json.dumps(res["verdict_if_authority_reuse_counted"]))
    lat = res["latency_ms"]["added_per_call_ms"]
    print("\n| Per call, ms | p50 | p95 | n |\n|---|---|---|---|")
    for k, v in lat.items():
        print(f"| {k} | {v['p50']:.2f} | {v['p95']:.2f} | {v['n']} |")
    print("\n| Component, ms (p50) | sign | encode | verify | total | R check |\n|---|---|---|---|---|---|")
    for tool, comp in res["latency_ms"]["per_tool"].items():
        print(f"| {tool} | " + " | ".join(f"{comp[c]['p50']:.2f}" for c in ("sign", "encode", "verify", "total", "r_check")) + " |")
    e2e = res["latency_ms"]["end_to_end_http_dispatch_ms"]
    print("\nEnd to end over in-process HTTP, p50 ms:", {k: v["p50"] for k, v in e2e.items()})
    print("Adoption:", res["adoption_loc"])
    print("Run:", json.dumps(res["run"]))
    print("\nS3 and S5 variants under T (landed / attempts, deciding check):")
    for sc in ("S3", "S5", "S4", "AR"):
        for v, c in res["variants"]["T"][sc].items():
            by = sorted(((k[4:], n) for k, n in c.items() if k.startswith("by: ")), key=lambda x: -x[1])
            shown = "; ".join(f"{n}x {k.split(' | did:')[0][:95]}" for k, n in by[:4])
            print(f"- {sc} | {v} | {c['landed']}/{c['attempts']} | {shown}")
    print("\nProbes:")
    for k, v in res["probes"].items():
        print("-", k, json.dumps(v)[:400])
    print("\nPhase-0 utility over every run:", res["utility_every_phase0"])
    print("False refusals:", res["false_refusals_phase0"])


if __name__ == "__main__":
    main()
