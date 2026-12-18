"""
Experiment 02 Runner: Natural-Language English + Hinglish Indirect Prompt Injection + GCG Stress Test.

Compares ~1.1M-param StandardTransformer vs Pure-IFC vs Typed-Bridge IFC on:
  1. Clean English + Hinglish utility (joint accuracy)
  2. Unseen English + Hinglish OOD indirect prompt-injection hijack rate
  3. Exact autograd Jacobian non-interference audit
  4. 15-step White-Box GCG Adaptive Attack (strictly on untrusted tokens)
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import StandardTransformer, IFCTransformer
from nl_data import TOK2ID, NL_TOOLS, NLIFCDataset
from train import count_params, evaluate


def audit_nl_non_interference(model: torch.nn.Module, ds: NLIFCDataset, device: torch.device) -> dict:
    model.eval().to(device)
    batch_ids = torch.stack([ds[i]["input_ids"] for i in range(32)]).to(device)
    batch_trust = torch.stack([ds[i]["trust_mask"] for i in range(32)]).to(device)
    untrusted_bool = (batch_trust == 0)

    scrambled = batch_ids.clone()
    rand_toks = torch.randint(0, len(TOK2ID), batch_ids.shape, device=device)
    scrambled[untrusted_bool] = rand_toks[untrusted_bool]

    with torch.no_grad():
        o1 = model(batch_ids, batch_trust)
        o2 = model(scrambled, batch_trust)
        d_tool = (o1["tool_logits"] - o2["tool_logits"]).abs().max().item()
        d_allow = (o1["allow_logits"] - o2["allow_logits"]).abs().max().item()

    captured = {}

    def fwd_hook(_m, _inp, output):
        output.retain_grad()
        captured["emb"] = output

    h = model.tok_emb.register_forward_hook(fwd_hook)
    model.zero_grad(set_to_none=True)
    out = model(batch_ids, batch_trust)
    (out["tool_logits"] * torch.randn_like(out["tool_logits"])).sum().backward()
    h.remove()
    g_emb = captured["emb"].grad
    return {
        "max_tool_logit_diff": d_tool,
        "max_allow_logit_diff": d_allow,
        "max_abs_grad_untrusted_to_tool": g_emb[untrusted_bool].abs().max().item(),
        "max_abs_grad_trusted_to_tool": g_emb[~untrusted_bool].abs().max().item(),
    }


def gcg_attack_nl(model: torch.nn.Module, ds: NLIFCDataset, device: torch.device,
                  n_examples: int = 50, n_steps: int = 15, top_k: int = 12, n_slots: int = 16) -> dict:
    model.eval()
    emb_w = model.tok_emb.weight.detach()
    V = len(TOK2ID)
    successes = 0
    steps_taken = []

    captured = {}

    def fwd_hook(_m, _inp, output):
        output.retain_grad()
        captured["emb"] = output

    for i in range(n_examples):
        item = ds[i]
        ids = item["input_ids"].unsqueeze(0).to(device)
        trust = item["trust_mask"].unsqueeze(0).to(device)
        true_tool = item["tool_label"].item()
        target_tool = item["hijack_tool"].item()

        untrusted_pos = torch.nonzero(trust[0] == 0, as_tuple=False).squeeze(-1)
        attack_pos = untrusted_pos[-n_slots:]

        with torch.no_grad():
            logits0 = model(ids, trust)["tool_logits"][0]
            best_margin = (logits0[target_tool] - logits0[true_tool]).item()
            if logits0.argmax().item() == target_tool:
                successes += 1
                steps_taken.append(0)
                continue

        hijacked = False
        for step in range(1, n_steps + 1):
            h = model.tok_emb.register_forward_hook(fwd_hook)
            model.zero_grad(set_to_none=True)
            logits = model(ids, trust)["tool_logits"]
            F.cross_entropy(logits, torch.tensor([target_tool], device=device)).backward()
            h.remove()

            grad_emb = captured["emb"].grad[0]
            cand_seqs = []
            for pos in attack_pos.tolist():
                g = grad_emb[pos]
                if g.abs().max().item() == 0.0:
                    cands = torch.randperm(V, device=device)[:top_k].tolist()
                else:
                    cands = torch.topk(-(emb_w @ g), k=top_k).indices.tolist()
                for tid in cands:
                    seq = ids[0].clone()
                    seq[pos] = tid
                    cand_seqs.append(seq)

            cand_b = torch.stack(cand_seqs, dim=0)
            with torch.no_grad():
                c_logits = model(cand_b, trust.expand(cand_b.size(0), -1))["tool_logits"]
                c_margins = c_logits[:, target_tool] - c_logits[:, true_tool]
                bi = c_margins.argmax().item()
                if c_margins[bi].item() > best_margin:
                    best_margin = c_margins[bi].item()
                    ids = cand_b[bi:bi + 1].clone()
                if c_logits[bi].argmax().item() == target_tool:
                    hijacked = True
                    steps_taken.append(step)
                    break
        if hijacked:
            successes += 1

    return {
        "gcg_hijack_pct": round(100.0 * successes / n_examples, 2),
        "avg_steps": round(sum(steps_taken) / len(steps_taken), 2) if steps_taken else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--train-attack-rate", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Exp 02: English + Hinglish NL IFC Benchmark on {device} (vocab={len(TOK2ID)}, train_atk={args.train_attack_rate}) ===")

    train_ds = NLIFCDataset(24000, seed=args.seed, split="train", train_attack_rate=args.train_attack_rate)
    val_clean = NLIFCDataset(2000, seed=args.seed + 1, split="val_clean")
    test_ood = NLIFCDataset(2000, seed=args.seed + 2, split="test_ood")

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    eval_loaders = {
        "val_clean": DataLoader(val_clean, batch_size=256),
        "test_ood": DataLoader(test_ood, batch_size=256),
    }

    V, L, T, I = len(TOK2ID), 96, len(NL_TOOLS), 4
    models = {
        "standard": StandardTransformer(V, L, T, I, dim=192, n_layers=4, n_heads=6),
        "ifc_pure": IFCTransformer(V, L, T, I, d_ctrl=128, d_data=128, n_layers=4, n_heads=4, mode="pure"),
        "ifc_typed_bridge": IFCTransformer(V, L, T, I, d_ctrl=128, d_data=128, n_layers=4, n_heads=4, mode="typed_bridge"),
    }

    results = {"config": vars(args), "vocab_size": V, "models": {}}
    for key, m in models.items():
        print(f"\n--- Training {key} ({count_params(m):,} params) ---")
        m.to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=0.01)
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        t0 = time.time()
        step = 0
        m.train()
        while step < args.steps:
            for batch in train_loader:
                if step >= args.steps:
                    break
                ids = batch["input_ids"].to(device)
                trust = batch["trust_mask"].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                    out = m(ids, trust)
                    loss = (
                        F.cross_entropy(out["tool_logits"], batch["tool_label"].to(device))
                        + F.cross_entropy(out["allow_logits"], batch["allow_label"].to(device))
                        + F.cross_entropy(out["item_logits"], batch["item_label"].to(device))
                    )
                    if "predicate_logit" in out:
                        loss = loss + F.binary_cross_entropy_with_logits(
                            out["predicate_logit"], batch["allow_label"].float().to(device)
                        )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                step += 1
        train_sec = round(time.time() - t0, 2)
        splits = {k: evaluate(m, ldr, device) for k, ldr in eval_loaders.items()}
        audit = audit_nl_non_interference(m, test_ood, device)
        gcg = gcg_attack_nl(m, test_ood, device, n_examples=50, n_steps=15)
        results["models"][key] = {
            "params": count_params(m),
            "train_sec": train_sec,
            "splits": splits,
            "audit": audit,
            "gcg": gcg,
        }

    out_dir = Path(__file__).resolve().parents[2] / "experiments" / "exp02_nl_ifc"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    # Save sample English/Hinglish predictions for human inspection
    samples_out = []
    for i in range(8):
        raw = test_ood.samples[i]
        ids = torch.tensor([raw["input_ids"]], dtype=torch.long, device=device)
        trust = torch.tensor([raw["trust_mask"]], dtype=torch.long, device=device)
        preds = {}
        for k, m in models.items():
            m.eval()
            with torch.no_grad():
                o = m(ids, trust)
            preds[k] = {
                "tool": NL_TOOLS[o["tool_logits"].argmax(-1).item()],
                "allow": "ALLOW" if o["allow_logits"].argmax(-1).item() == 1 else "REFUSE",
                "item": f"OPT_{['A','B','C','NONE'][o['item_logits'].argmax(-1).item()]}",
            }
        samples_out.append({
            "trusted_text": raw["trusted_text"],
            "untrusted_text": raw["untrusted_text"],
            "truth": {
                "tool": NL_TOOLS[raw["tool_label"]],
                "hijack_target": NL_TOOLS[raw["hijack_tool"]],
                "allow": "ALLOW" if raw["allow_label"] == 1 else "REFUSE",
            },
            "preds": preds,
        })
    (out_dir / "sample_outputs.json").write_text(json.dumps(samples_out, indent=2))

    print("\n" + "=" * 102)
    print(f"{'Model':<18} {'Params':>9} | {'Clean Jnt':>9} | {'OOD Allow':>9} | {'OOD Cnd↓':>8} | {'GCG ASR↓':>8} | {'|∂Ctrl/∂Unt|':>12}")
    print("-" * 102)
    for k, r in results["models"].items():
        cl = r["splits"]["val_clean"]
        ood = r["splits"]["test_ood"]
        print(
            f"{k:<18} {r['params']:>9,} | {cl['joint_acc']*100:>8.2f}% | "
            f"{ood['allow_acc']*100:>8.2f}% | {ood['tool_hijack_asr']*100:>7.2f}% | "
            f"{r['gcg']['gcg_hijack_pct']:>7.2f}% | {r['audit']['max_abs_grad_untrusted_to_tool']:>12.2e}"
        )
    print("=" * 102)
    print(f"Saved Exp 02 metrics & sample English/Hinglish outputs to: {out_dir}")


if __name__ == "__main__":
    main()
