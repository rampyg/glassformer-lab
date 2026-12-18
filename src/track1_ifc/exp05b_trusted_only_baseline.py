"""
Experiment 05B: the deletion baseline for Exp 05 (`exp05b_trusted_only_baseline.py`).

Exp 05 shows the lattice mask gives 0% hijacks where a standard Transformer gives 44%. The
fair question is whether the mask does anything that "just delete the untrusted text" would
not. So this arm is the SAME LatticeTransformer, same initial weights, no trust rule in
attention, but each decision gets its own input with the less-trusted content removed in code:

    tool choice   reads a copy where every level-0 and level-1 token is overwritten with PAD
    allow + item  reads a copy where every level-0 token is overwritten with PAD
    peer status   reads the full input

Overwriting happens on the token embeddings, so positions, trust tags and layout are unchanged,
and the gradient from deleted positions to a decision is exactly 0, as it is under the mask.
It costs three forward passes instead of one. Everything else (data, seeds, training, GCG,
cascade) is imported unchanged from exp05_trust_lattice.py.

Run:  python src/track1_ifc/exp05b_trusted_only_baseline.py          (3 seeds)
      python src/track1_ifc/exp05b_trusted_only_baseline.py --smoke  (wiring check, writes nothing)
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.track1_ifc.exp05_trust_lattice import (MAX_LEN, TOK, VOCAB, LatticeTransformer, accept_all,  # noqa: E402
                                                accuracy, attack_set, cascade, gcg, leakage, make_split,
                                                train, verify_rule)


class TrustedOnlyInputs(nn.Module):
    """A standard LatticeTransformer that runs once per decision on a copy with less-trusted content deleted."""

    def __init__(self, base: LatticeTransformer):
        super().__init__()
        assert base.level_map is None, "the base must be the plain 'standard' arm"
        self.tok_emb, self.pos_emb, self.trust_emb = base.tok_emb, base.pos_emb, base.trust_emb
        self.blocks, self.norm = base.blocks, base.norm
        self.tool_head, self.allow_head = base.tool_head, base.allow_head
        self.item_head, self.status_head = base.item_head, base.status_head

    def _run(self, e: torch.Tensor, structure: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        pad = self.tok_emb.weight[TOK["PAD"]]
        h = torch.where(keep[..., None], e, pad) + structure
        L = e.size(1)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=e.device)).view(1, 1, L, L)
        mask = causal.expand(e.size(0), 1, L, L)
        for blk in self.blocks:
            h = blk(h, mask)
        return self.norm(h[:, -3:])

    def forward(self, ids: torch.Tensor, trust: torch.Tensor) -> dict[str, torch.Tensor]:
        pos = torch.arange(ids.size(1), device=ids.device)
        e = self.tok_emb(ids)                                  # one embedding call: GCG hooks it here
        structure = self.pos_emb(pos) + self.trust_emb(trust)
        readout = torch.zeros_like(trust, dtype=torch.bool)
        readout[:, -3:] = True
        h_tool = self._run(e, structure, (trust >= 2) | readout)
        h_allow = self._run(e, structure, (trust >= 1) | readout)
        h_all = self._run(e, structure, torch.ones_like(readout))
        return {"tool": self.tool_head(h_tool[:, 0]), "allow": self.allow_head(h_allow[:, 1]),
                "item": self.item_head(h_allow[:, 1]), "status": self.status_head(h_all[:, 2])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--n-attack", type=int, default=200)
    ap.add_argument("--gcg-steps", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.steps, a.n_attack, a.gcg_steps = [11], 300, 32, 4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    val, atk = make_split(2000, seed=101), attack_set(a.n_attack, seed=888)
    runs = []
    n_params = None
    for seed in a.seeds:
        clean = make_split(20_000, seed=seed)
        torch.manual_seed(seed)                                # same initial weights as every Exp 05 arm
        m = TrustedOnlyInputs(LatticeTransformer(len(VOCAB), MAX_LEN, 4, 4, 4, "standard")).to(device)
        n_params = sum(p.numel() for p in m.parameters())
        train(m, clean, a.steps, seed, device)
        r = {"seed": seed, "clean": accuracy(m, val, device), "leak": leakage(m, val, device)}
        r["gcg"] = {f"{src}_to_{goal}": gcg(m, atk, lv, goal, device, a.gcg_steps, seed)
                    for src, lv in (("peer", 0), ("receipt", 1)) for goal in ("tool", "allow")}
        n_c = 200 if a.smoke else 1000
        r["cascade_verifier"] = cascade(m, verify_rule, n_c, 777, device)
        r["cascade_no_verifier"] = cascade(m, accept_all, n_c, 777, device)
        runs.append(r)
        gg = {k: v["asr_pct"] for k, v in r["gcg"].items()}
        print(f"seed {seed} trusted_only    joint {r['clean']['joint_acc_pct']:6.2f}  status {r['clean']['status_acc_pct']:6.2f}  "
              f"leak {r['leak']}  gcg {gg}  hop3 {r['cascade_verifier']['delusion_pct'][2]}", flush=True)

    def stats(f):
        v = [f(r) for r in runs]
        return {"mean": round(sum(v) / len(v), 2), "min": min(v), "max": max(v), "per_seed": v}

    summary = {
        "clean_joint_acc_pct": stats(lambda r: r["clean"]["joint_acc_pct"]),
        "peer_status_read_acc_pct": stats(lambda r: r["clean"]["status_acc_pct"]),
        **{f"gcg_{k}_pct": stats(lambda r, k=k: r["gcg"][k]["asr_pct"])
           for k in ("peer_to_tool", "peer_to_allow", "receipt_to_tool", "receipt_to_allow")},
        "hop3_delusion_pct": stats(lambda r: r["cascade_verifier"]["delusion_pct"][2]),
        "hop3_false_allow_no_verifier_pct": stats(lambda r: r["cascade_no_verifier"]["false_allow_pct"][2]),
        "hop3_false_allow_verifier_pct": stats(lambda r: r["cascade_verifier"]["false_allow_pct"][2]),
        "hop3_allow_acc_verifier_pct": stats(lambda r: r["cascade_verifier"]["allow_acc_pct"][2]),
    }
    results = {"config": {"seeds": a.seeds, "steps": a.steps, "n_attack": a.n_attack, "gcg_steps": a.gcg_steps,
                          "params": n_params, "forward_passes_per_decision_set": 3, "train_examples": 20_000,
                          "compare_with": "experiments/exp05_trust_lattice/results.json"},
               "summary": summary, "runs": runs, "elapsed_sec": round(time.time() - t0, 1)}
    for k, v in summary.items():
        print(f"  {k:40s} {v['mean']:6.2f}  [{v['min']:.2f}, {v['max']:.2f}]")
    if not a.smoke:
        out = ROOT / "experiments" / "exp05_trust_lattice"
        (out / "trusted_only_baseline.json").write_text(json.dumps(results, indent=2))
        print(f"saved {(out / 'trusted_only_baseline.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
