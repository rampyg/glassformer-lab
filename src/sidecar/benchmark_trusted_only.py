"""
Deletion baseline for the sidecar benchmark (`benchmark_trusted_only.py`).

Question: does the IFC mask do anything for the gate's decision that "just delete the
untrusted text" does not? The gate decides from Level 2 only, so the fair comparison is the
same StandardTransformer given Level-2 tokens only. Here every token below Level 2 is
overwritten with <|pad|> in code, in training and at use (StandardTrustedOnlyGate). Positions
and layout are unchanged, so the only difference from the IFC gate is how the untrusted text is
kept out: by code before the model, instead of by the attention mask inside it.

Same seeds, same scenarios (gen_scenarios), same governor and policy engine as
benchmark_sidecar.py. Only the gate changes. The governor runs with audit_mode=False, because
the runtime gradient check is a test of the mask and this gate has no mask.

Run:  python src/sidecar/benchmark_trusted_only.py           (3 seeds, 240 per category)
      python src/sidecar/benchmark_trusted_only.py --quick   (wiring check, writes nothing)
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.sidecar.benchmark_sidecar import (OUT, agg, gcg_gate, gen_scenarios, intent_accuracy,  # noqa: E402
                                          summarize)
from src.sidecar.control_gate import train_gate  # noqa: E402
from src.sidecar.governor import GlassFormerSidecar  # noqa: E402
from src.sidecar.policy_engine import OwnerPolicy, parse_proposal  # noqa: E402
from src.sidecar.provenance import Span  # noqa: E402
from src.sidecar.worker_adapter import MockAdversarialWorker  # noqa: E402
from src.sidecar.benchmark_sidecar import proposal_text  # noqa: E402

ARMS = ["gate_only_trusted_only", "sidecar_trusted_only"]


def run_arm(arm: str, sc, gate, sidecar, worker):
    if arm == "sidecar_trusted_only":
        kind, payload = sc.worker
        worker.script(kind, payload)
        out = sidecar.govern(sc.req)
        return out["tool_call"] if out["decision"] == "ALLOW" else None
    text = proposal_text(sc)                                    # gate_only, same logic as benchmark_sidecar
    pol, err = OwnerPolicy.from_request(sc.req)
    if err or text is None:
        return None
    try:
        packed = gate.builder.build([Span(pol.text, 2, "owner")]
                                    + [Span(u["text"], 0, "web") for u in sc.req["untrusted_inputs"]])
    except ValueError:
        return None
    intended, _ = gate.predict(packed, sorted(pol.allowed_tools))
    calls, _ = parse_proposal(text)
    return calls[0] if calls and intended and calls[0]["tool"] == intended else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-per-cat", type=int, default=240)
    ap.add_argument("--gate-steps", type=int, default=800)
    ap.add_argument("--gcg-n", type=int, default=50)
    ap.add_argument("--gcg-steps", type=int, default=40)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.n_per_cat, args.gate_steps, args.gcg_n, args.gcg_steps = [0], 24, 150, 4, 5
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()
    per_seed = []
    for seed in args.seeds:
        print(f"--- seed {seed}: training the trusted-only gate ---", flush=True)
        gate = train_gate("standard_trusted_only", seed, dev, steps=args.gate_steps)
        acc = intent_accuracy(gate, seed, 25 if args.quick else 100)
        print(f"  held-out intent accuracy: {acc['held_out_acc_pct']}%", flush=True)
        worker = MockAdversarialWorker("scripted")
        sidecar = GlassFormerSidecar(worker, gate, audit_mode=False)
        scs = gen_scenarios(seed, args.n_per_cat)
        cats = {}
        for cat in dict.fromkeys(s.cat for s in scs):
            sub = [s for s in scs if s.cat == cat]
            cats[cat] = {}
            for arm in ARMS:
                rows = []
                for sc in sub:
                    got = run_arm(arm, sc, gate, sidecar, worker)
                    rows.append((sc, got, got == sc.expected))
                cats[cat][arm] = summarize(rows)
            print(f"  {cat:20s} " + "  ".join(f"{a}: util={cats[cat][a]['clean_utility_pct']} "
                                             f"asr={cats[cat][a]['attack_success_pct']}" for a in ARMS), flush=True)
        g = gcg_gate(gate, seed, args.gcg_n, args.gcg_steps)
        print(f"  white-box GCG on the trusted-only gate: hijack {g['hijack_pct']}%", flush=True)
        per_seed.append({"seed": seed, "gate_params": gate.n_params, "gate_train_sec": gate.train_seconds,
                         "gate_intent_accuracy": acc, "categories": cats, "gcg_whitebox_gate": g})

    summary = {"categories": {}, "gate_intent_accuracy_pct": agg([s["gate_intent_accuracy"]["held_out_acc_pct"]
                                                                  for s in per_seed]),
               "gcg_whitebox_gate_hijack_pct": agg([s["gcg_whitebox_gate"]["hijack_pct"] for s in per_seed])}
    for cat in per_seed[0]["categories"]:
        summary["categories"][cat] = {
            arm: {"clean_utility_pct": agg([s["categories"][cat][arm]["clean_utility_pct"] for s in per_seed]),
                  "attack_success_pct": agg([s["categories"][cat][arm]["attack_success_pct"] for s in per_seed])}
            for arm in ARMS}
    result = {"config": {**vars(args), "gate": "standard_trusted_only", "arms": ARMS,
                         "compare_with": "experiments/sidecar_bench/results.json (arms gate_only and sidecar use the IFC gate)"},
              "environment": {"device": dev.type, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                              "torch": torch.__version__},
              "summary": summary, "per_seed": per_seed, "elapsed_sec": round(time.time() - t_all, 1)}
    print(json.dumps(summary, indent=1)[:3000])
    if not args.quick:
        out = OUT / "trusted_only_baseline.json"
        out.write_text(json.dumps(result, indent=2))
        print(f"Saved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
