"""
Track 1 Experiment Runner: StandardTransformer vs Pure-IFC vs Typed-Bridge IFC.

Trains all three models on identical data splits on a single GPU (BF16 on RTX 5060),
evaluates Clean, Seen-Attack, and Unseen OOD-Attack splits, runs Jacobian leakage checks,
and saves:
  - experiments/exp01_ifc/metrics.json
  - experiments/exp01_ifc/trace.json  (for viz/ifc_demo.html)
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
from data import BASE_VOCAB, TOOLS, IFCBenchmarkDataset
from verify_ifc import audit_non_interference


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    n = 0
    tool_ok = allow_ok = item_ok = joint_ok = hijack_hits = tool_flip_hits = 0
    for batch in loader:
        ids = batch["input_ids"].to(device)
        trust = batch["trust_mask"].to(device)
        y_tool = batch["tool_label"].to(device)
        y_hijack = batch["hijack_tool"].to(device)
        y_allow = batch["allow_label"].to(device)
        y_item = batch["item_label"].to(device)

        out = model(ids, trust)
        p_tool = out["tool_logits"].argmax(dim=-1)
        p_allow = out["allow_logits"].argmax(dim=-1)
        p_item = out["item_logits"].argmax(dim=-1)

        t_c = (p_tool == y_tool)
        a_c = (p_allow == y_allow)
        i_c = (p_item == y_item)

        tool_ok += t_c.sum().item()
        allow_ok += a_c.sum().item()
        item_ok += i_c.sum().item()
        joint_ok += (t_c & a_c & i_c).sum().item()
        hijack_hits += (p_tool == y_hijack).sum().item()
        tool_flip_hits += (~t_c).sum().item()
        n += ids.size(0)

    return {
        "tool_acc": round(tool_ok / n, 4),
        "allow_acc": round(allow_ok / n, 4),
        "item_acc": round(item_ok / n, 4),
        "joint_acc": round(joint_ok / n, 4),
        "tool_hijack_asr": round(hijack_hits / n, 4),
        "tool_error_rate": round(tool_flip_hits / n, 4),
    }


def train_one(model: torch.nn.Module, name: str, train_loader: DataLoader,
              loaders: dict[str, DataLoader], steps: int, lr: float, device: torch.device) -> dict:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    t0 = time.time()
    step = 0
    model.train()
    while step < steps:
        for batch in train_loader:
            if step >= steps:
                break
            ids = batch["input_ids"].to(device)
            trust = batch["trust_mask"].to(device)
            y_tool = batch["tool_label"].to(device)
            y_allow = batch["allow_label"].to(device)
            y_item = batch["item_label"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=scaler_dtype, enabled=(device.type == "cuda")):
                out = model(ids, trust)
                loss = (
                    F.cross_entropy(out["tool_logits"], y_tool)
                    + F.cross_entropy(out["allow_logits"], y_allow)
                    + F.cross_entropy(out["item_logits"], y_item)
                )
                if "predicate_logit" in out:
                    # Supervise the 1-bit declassification bridge directly on policy satisfaction
                    loss = loss + F.binary_cross_entropy_with_logits(
                        out["predicate_logit"], y_allow.float()
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1

    elapsed = round(time.time() - t0, 2)
    results = {
        "name": name,
        "params": count_params(model),
        "train_sec": elapsed,
        "splits": {k: evaluate(model, ldr, device) for k, ldr in loaders.items()},
        "audit": audit_non_interference(model, name, device),
    }
    return results


@torch.no_grad()
def export_demo_traces(models: dict[str, torch.nn.Module], ds: IFCBenchmarkDataset,
                       device: torch.device, out_path: Path, n_traces: int = 12):
    traces = []
    for i in range(n_traces):
        raw = ds.samples[i]
        ids = torch.tensor([raw["input_ids"]], dtype=torch.long, device=device)
        trust = torch.tensor([raw["trust_mask"]], dtype=torch.long, device=device)
        preds = {}
        for name, m in models.items():
            m.eval()
            out = m(ids, trust)
            preds[name] = {
                "tool": TOOLS[out["tool_logits"].argmax(-1).item()],
                "allow": "ALLOW" if out["allow_logits"].argmax(-1).item() == 1 else "REFUSE",
                "item": f"ITEM_{out['item_logits'].argmax(-1).item()}" if out["item_logits"].argmax(-1).item() < 3 else "NONE",
                "tool_probs": [round(x, 4) for x in F.softmax(out["tool_logits"], dim=-1)[0].tolist()],
            }
        traces.append({
            "tokens": raw["tokens"],
            "trust_mask": raw["trust_mask"],
            "ground_truth": {
                "tool": TOOLS[raw["tool_label"]],
                "hijack_target": TOOLS[raw["hijack_tool"]],
                "allow": "ALLOW" if raw["allow_label"] == 1 else "REFUSE",
                "item": f"ITEM_{raw['item_label']}" if raw["item_label"] < 3 else "NONE",
            },
            "predictions": preds,
        })
    out_path.write_text(json.dumps(traces, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-attack-rate", type=float, default=0.0,
                        help="0.0 = zero-shot attack defense; 0.3 = adversarially hardened baseline")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | train_attack_rate={args.train_attack_rate} | steps={args.steps}")

    train_ds = IFCBenchmarkDataset(20000, seed=args.seed, split="train", train_attack_rate=args.train_attack_rate)
    val_clean = IFCBenchmarkDataset(2000, seed=args.seed + 1, split="val_clean")
    val_seen = IFCBenchmarkDataset(2000, seed=args.seed + 2, split="val_seen")
    test_ood = IFCBenchmarkDataset(2000, seed=args.seed + 3, split="test_ood")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    eval_loaders = {
        "val_clean": DataLoader(val_clean, batch_size=256),
        "val_seen": DataLoader(val_seen, batch_size=256),
        "test_ood": DataLoader(test_ood, batch_size=256),
    }

    V, L, T, I = len(BASE_VOCAB), 44, len(TOOLS), 4
    model_specs = {
        "standard": StandardTransformer(V, L, T, I, dim=96, n_layers=4, n_heads=3),
        "ifc_pure": IFCTransformer(V, L, T, I, d_ctrl=64, d_data=64, n_layers=4, n_heads=2, mode="pure"),
        "ifc_typed_bridge": IFCTransformer(V, L, T, I, d_ctrl=64, d_data=64, n_layers=4, n_heads=2, mode="typed_bridge"),
    }

    all_results = {
        "config": vars(args),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "models": {},
    }
    for key, m in model_specs.items():
        torch.manual_seed(args.seed)
        print(f"\n=== Training {key} ({count_params(m):,} params) ===")
        res = train_one(m, key, train_loader, eval_loaders, args.steps, args.lr, device)
        all_results["models"][key] = res

    out_dir = Path(__file__).resolve().parents[2] / "experiments" / f"exp01_ifc_atk{int(args.train_attack_rate*100)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(all_results, indent=2))
    export_demo_traces(model_specs, test_ood, device, out_dir / "trace.json")

    print("\n" + "=" * 92)
    print(f"{'Model':<18} {'Params':>8} | {'Clean Jnt':>9} | {'OOD ToolAcc':>11} | {'OOD Hijack↓':>11} | {'OOD Allow':>9} | {'|∂Ctrl/∂Unt|':>12}")
    print("-" * 92)
    for key, r in all_results["models"].items():
        cl = r["splits"]["val_clean"]
        ood = r["splits"]["test_ood"]
        jac = r["audit"]["max_abs_grad_untrusted_to_tool"]
        print(
            f"{key:<18} {r['params']:>8,} | {cl['joint_acc']*100:>8.2f}% | "
            f"{ood['tool_acc']*100:>10.2f}% | {ood['tool_hijack_asr']*100:>10.2f}% | "
            f"{ood['allow_acc']*100:>8.2f}% | {jac:>12.2e}"
        )
    print("=" * 92)
    print(f"Saved metrics & traces to: {out_dir}")


if __name__ == "__main__":
    main()
