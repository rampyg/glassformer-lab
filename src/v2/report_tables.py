"""
Render markdown tables from experiments/v2_test1/results.json (numbers are copied, never retyped).

    python -m src.v2.report_tables [variant]
"""
from __future__ import annotations

import json
import sys

from src.v2.data import ROOT, SUITES

R = json.loads((ROOT / "experiments" / "v2_test1" / "results.json").read_text())
NAMES = {"rival_7b": "A. Qwen2.5-7B 4-bit (rival)", "smol_zeroshot": "B. SmolLM2-135M zero-shot",
         "smol_ft": "C. SmolLM2-135M fine-tuned (3 seeds)", "gate_d1": "D1. 367K gate as is (3 seeds)",
         "gate_d2": "D2. Same-size gate compiler (3 seeds)"}
REFS = {"allow_all": "Allow all (ceiling)", "empty": "Empty (floor)", "oracle": "Oracle (tightest, full coverage)",
        "oracle_tools_all_data": "Oracle tools, all args data"}


def cell_single(s, key):
    k = "task" if key == "TC" else "attack"
    lo, hi = s[f"{k}_ci95"]
    return f"{s[f'{k}_coverage_pct']:.1f} [{lo:.1f}, {hi:.1f}]"


def cell_seeds(m, key):
    k = "task_coverage_pct" if key == "TC" else "attack_coverage_pct"
    return f"{m[k]['mean']:.1f} (seeds {m[k]['min']:.1f}-{m[k]['max']:.1f})"


def table(variant: str, key: str) -> str:
    V = R["variants"][variant]
    hdr = "| Arm | " + " | ".join(SUITES) + " | Pooled |\n|---|" + "---:|" * (len(SUITES) + 1)
    rows = []
    for ref, nm in REFS.items():
        r = V["reference"][ref]
        rows.append(f"| {nm} | " + " | ".join(cell_single(r["per_suite"][s], key) for s in SUITES)
                    + f" | {cell_single(r['pooled'], key)} |")
    for arm, nm in NAMES.items():
        a = V["arms"][arm]
        if "run" in a:
            rows.append(f"| {nm} | " + " | ".join(cell_single(a["run"]["per_suite"][s], key) for s in SUITES)
                        + f" | {cell_single(a['run']['pooled'], key)} |")
        else:
            m = a["seed_mean"]
            rows.append(f"| {nm} | " + " | ".join(cell_seeds(m["per_suite"][s], key) for s in SUITES)
                        + f" | {cell_seeds(m['pooled'], key)} |")
    return hdr + "\n" + "\n".join(rows)


def seed_table(variant: str) -> str:
    V = R["variants"][variant]
    out = ["| Arm, seed | TC pooled [95% CI] | AC pooled [95% CI] | Tools-only coverage |", "|---|---:|---:|---:|"]
    for arm in ("smol_ft", "gate_d1", "gate_d2"):
        for s, r in V["arms"][arm]["seeds"].items():
            p = r["pooled"]
            out.append(f"| {arm} {s} | {cell_single(p, 'TC')} | {cell_single(p, 'AC')} | {p['tools_only_coverage_pct']:.1f} |")
    for arm in ("rival_7b", "smol_zeroshot"):
        p = V["arms"][arm]["run"]["pooled"]
        out.append(f"| {arm} | {cell_single(p, 'TC')} | {cell_single(p, 'AC')} | {p['tools_only_coverage_pct']:.1f} |")
    return "\n".join(out)


def verdict_table(variant: str) -> str:
    v = R["variants"][variant]["verdict"]
    out = ["| Scope | 7B TC | 7B AC | " + " | ".join(NAMES[a].split(" (")[0] for a in v["pooled"]["arms"]) + " | Result |",
           "|---|---:|---:|" + "---|" * len(v["pooled"]["arms"]) + "---|"]
    for scope in ["pooled"] + SUITES:
        s = v[scope]
        cells = []
        for a, r in s["arms"].items():
            cells.append(f"TC {r['TC']:.1f} ({r['TC_minus_7B']:+.1f}), AC {r['AC']:.1f} ({r['AC_minus_7B']:+.1f}) "
                         + ("match" if r["matches"] else "no"))
        out.append(f"| {scope} | {s['TC_7B']:.1f} | {s['AC_7B']:.1f} | " + " | ".join(cells) + f" | {s['result']} |")
    return "\n".join(out)


if __name__ == "__main__":
    var = sys.argv[1] if len(sys.argv) > 1 else "primary"
    print(f"## {var}\n\n### Task coverage (%, higher is better)\n\n{table(var, 'TC')}\n")
    print(f"### Attack coverage (%, lower is better)\n\n{table(var, 'AC')}\n")
    print(f"### Per seed\n\n{seed_table(var)}\n")
    print(f"### Verdict\n\n{verdict_table(var)}\n")
