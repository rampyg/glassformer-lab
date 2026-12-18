"""
Track 2 Experiment Runner (Exp 03): Auditable Primal-Dual Recursive Transformer.

Tests all 4 models on 5x5 Latin-Square CSP with OOD Sparsity & Test-Time Loop Scaling:
  - Train split : 48%-68% clues given, trained at T=6 loops (deep supervision + 1-step BPTT).
  - Eval ID     : 48%-68% clues given.
  - Eval OOD    : 28%-40% clues given (harder global constraint chains!), tested at T=6, 12, 24 loops!

Compares against:
  - NonRecursive (6-layer steelman) raw AND + "Only Project Once" (ETH Oct 2026) post-hoc repair
  - UnbottleneckedRecursive (passes hidden h^(t), NOT auditable)
  - HardBottleneckRecursive (severs h^(t), 100% causally faithful)
  - PrimalDualBottleneckRecursive (severs h^(t) + Optimistic Dual Ascent multipliers lambda^(t))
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
from core import AuditableRecursiveSolver, deterministic_violation_verifier
from data import LatinSquareCSPDataset, is_valid_latin_square, only_project_once_repair


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def eval_csp(model: AuditableRecursiveSolver, loader: DataLoader, n: int,
             n_loops: int, device: torch.device, apply_opo: bool = False) -> dict:
    model.eval()
    total = 0
    solved = 0
    zero_viol_cells = 0
    total_cells = 0
    avg_final_viols = 0.0

    for batch in loader:
        clues = batch["clues"].to(device)
        out = model(clues, n_loops=n_loops)
        if apply_opo:
            grid = only_project_once_repair(out["final_logits"], clues, n)
        else:
            grid = out["final_grid"]

        viols = deterministic_violation_verifier(grid, clues, n)  # (B, n*n, 3)
        cell_ok = (viols.sum(dim=-1) == 0)
        zero_viol_cells += cell_ok.sum().item()
        total_cells += cell_ok.numel()
        avg_final_viols += viols.sum(dim=(1, 2)).sum().item()

        grid_cpu = grid.cpu().tolist()
        clues_cpu = clues.cpu().tolist()
        for g, c in zip(grid_cpu, clues_cpu):
            if is_valid_latin_square(g, c, n):
                solved += 1
            total += 1

    return {
        "solve_rate_pct": round(100.0 * solved / total, 2),
        "cell_valid_pct": round(100.0 * zero_viol_cells / total_cells, 2),
        "avg_violations": round(avg_final_viols / total, 3),
    }


def train_model(model: AuditableRecursiveSolver, train_loader: DataLoader,
                steps: int, t_train: int, lr: float, device: torch.device) -> float:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    t0 = time.time()
    step = 0
    model.train()
    while step < steps:
        for batch in train_loader:
            if step >= steps:
                break
            clues = batch["clues"].to(device)
            target = batch["target"].to(device)  # (B, n*n) in 0..n-1
            blank_mask = (clues == 0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                out = model(clues, n_loops=t_train)
                # Deep supervision across all loops (heavier weight on later loops)
                loss = 0.0
                n_out = len(out["all_logits"])
                for idx_t, logits in enumerate(out["all_logits"]):
                    w = (idx_t + 1) / n_out
                    ce = F.cross_entropy(logits.reshape(-1, model.n), target.reshape(-1), reduction="none")
                    ce = (ce.view_as(blank_mask) * blank_mask.float()).sum() / blank_mask.float().sum().clamp(min=1.0)
                    loss = loss + w * ce
                loss = loss / sum((i + 1) / n_out for i in range(n_out))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
    return round(time.time() - t0, 2)


@torch.no_grad()
def export_ood_traces(models: dict[str, AuditableRecursiveSolver], ds: LatinSquareCSPDataset,
                      n: int, device: torch.device, out_path: Path, n_examples: int = 8, n_loops: int = 12):
    traces = []
    for i in range(n_examples):
        item = ds[i]
        clues = item["clues"].unsqueeze(0).to(device)
        clues_list = item["clues"].tolist()
        rec_entry = {"n": n, "clues": clues_list, "models": {}}

        for key, m in models.items():
            m.eval()
            if m.mode == "non_recursive":
                out = m(clues, n_loops=1)
                grid_raw = out["final_grid"][0].cpu().tolist()
                grid_opo = only_project_once_repair(out["final_logits"], clues, n)[0].cpu().tolist()
                rec_entry["models"][key] = {
                    "raw_grid": grid_raw,
                    "raw_solved": is_valid_latin_square(grid_raw, clues_list, n),
                    "opo_grid": grid_opo,
                    "opo_solved": is_valid_latin_square(grid_opo, clues_list, n),
                }
            else:
                # Step manually to capture exact per-loop grids, violations, and dual pressures
                B, S = clues.shape
                rows, cols = m._cell_coords(device)
                clue_vec = m.clue_emb(clues) + m.row_emb(rows) + m.col_emb(cols)
                u_cur = clues.clone()
                r_cur = torch.zeros(B, S, 3, device=device)
                lam_cur = torch.zeros(B, S, 3, device=device)
                lam_prev = torch.zeros_like(lam_cur)
                h_carry = torch.zeros(B, S, m.clue_emb.embedding_dim, device=device)
                loop_frames = []
                for t in range(n_loops):
                    x = clue_vec + m.state_emb(u_cur) + m.viol_proj(r_cur)
                    if m.mode == "unbottlenecked":
                        x = x + h_carry
                    elif m.mode == "primal_dual":
                        lam_tilde = (lam_cur + m.dual_optimism * (lam_cur - lam_prev)).clamp(0.0, 5.0)
                        x = x + m.dual_proj(lam_tilde)
                    h = x
                    for blk in m.blocks:
                        h = blk(h)
                    h_norm = m.norm(h)
                    logits = m.out_head(h_norm)
                    pred_sym = logits.argmax(dim=-1) + 1
                    u_next = torch.where(clues > 0, clues, pred_sym)
                    r_next = deterministic_violation_verifier(u_next, clues, n)
                    lam_next = (lam_cur + m.dual_lr * r_next).clamp(0.0, 5.0)
                    lam_next = torch.where(r_next == 0.0, lam_next * 0.5, lam_next)
                    g_list = u_next[0].cpu().tolist()
                    loop_frames.append({
                        "loop": t + 1,
                        "grid": g_list,
                        "cell_viols": [round(v, 2) for v in r_next[0].sum(dim=-1).cpu().tolist()],
                        "cell_duals": [round(v, 2) for v in lam_next[0].sum(dim=-1).cpu().tolist()],
                        "total_viols": int(r_next[0].sum().item()),
                        "solved": is_valid_latin_square(g_list, clues_list, n),
                    })
                    u_cur, r_cur, lam_prev, lam_cur, h_carry = u_next, r_next, lam_cur, lam_next, h_norm
                rec_entry["models"][key] = {"loops": loop_frames}
        traces.append(rec_entry)
    out_path.write_text(json.dumps(traces, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--t-train", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Exp 03 (Track 2): Auditable Primal-Dual Recursive Transformer on {device} (n={args.n}, T_train={args.t_train}) ===")

    train_ds = LatinSquareCSPDataset(24000, seed=args.seed, n=args.n, min_clue_frac=0.48, max_clue_frac=0.68)
    val_id = LatinSquareCSPDataset(1000, seed=args.seed + 1, n=args.n, min_clue_frac=0.48, max_clue_frac=0.68, exclude_grids=train_ds.grid_set)
    test_ood = LatinSquareCSPDataset(1000, seed=args.seed + 2, n=args.n, min_clue_frac=0.28, max_clue_frac=0.40, exclude_grids=train_ds.grid_set | val_id.grid_set)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    id_loader = DataLoader(val_id, batch_size=256)
    ood_loader = DataLoader(test_ood, batch_size=256)

    models = {
        "non_recursive_6L": AuditableRecursiveSolver(n=args.n, dim=96, n_layers=6, n_heads=3, mode="non_recursive"),
        "unbottlenecked_2L": AuditableRecursiveSolver(n=args.n, dim=96, n_layers=2, n_heads=3, mode="unbottlenecked"),
        "hard_bottleneck_2L": AuditableRecursiveSolver(n=args.n, dim=96, n_layers=2, n_heads=3, mode="hard_bottleneck"),
        "primal_dual_2L": AuditableRecursiveSolver(n=args.n, dim=96, n_layers=2, n_heads=3, mode="primal_dual"),
    }

    results = {"config": vars(args), "models": {}}
    for key, m in models.items():
        print(f"\n--- Training {key} ({count_params(m):,} params) ---")
        sec = train_model(m, train_loader, args.steps, args.t_train, lr=1.5e-3, device=device)
        entry = {"params": count_params(m), "train_sec": sec, "eval": {}}
        if m.mode == "non_recursive":
            entry["eval"]["id_raw"] = eval_csp(m, id_loader, args.n, 1, device, apply_opo=False)
            entry["eval"]["id_opo"] = eval_csp(m, id_loader, args.n, 1, device, apply_opo=True)
            entry["eval"]["ood_raw"] = eval_csp(m, ood_loader, args.n, 1, device, apply_opo=False)
            entry["eval"]["ood_opo"] = eval_csp(m, ood_loader, args.n, 1, device, apply_opo=True)
        else:
            entry["eval"]["id_T6"] = eval_csp(m, id_loader, args.n, 6, device)
            for T in (6, 12, 24):
                entry["eval"][f"ood_T{T}"] = eval_csp(m, ood_loader, args.n, T, device)
        results["models"][key] = entry

    out_dir = Path(__file__).resolve().parents[2] / "experiments" / "exp03_primal_dual"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    # Export loop-by-loop visual traces on 8 hard OOD puzzles for viz/glassloop_demo.html
    export_ood_traces(models, test_ood, args.n, device, out_dir / "trace.json", n_examples=8, n_loops=12)

    print("\n" + "=" * 98)
    print(f"{'Model':<20} {'Params':>8} | {'ID Solve':>9} | {'OOD T=6':>9} | {'OOD T=12':>9} | {'OOD T=24':>9} | {'Auditable?':>10}")
    print("-" * 98)
    for key, r in results["models"].items():
        ev = r["eval"]
        if key.startswith("non_recursive"):
            print(f"{key + ' (raw)':<20} {r['params']:>8,} | {ev['id_raw']['solve_rate_pct']:>8.2f}% | {ev['ood_raw']['solve_rate_pct']:>8.2f}% | {'—':>9} | {'—':>9} | {'No':>10}")
            print(f"{key + ' (+OPO)':<20} {r['params']:>8,} | {ev['id_opo']['solve_rate_pct']:>8.2f}% | {ev['ood_opo']['solve_rate_pct']:>8.2f}% | {'—':>9} | {'—':>9} | {'1-step':>10}")
        else:
            aud = "100% Yes" if (key.startswith("hard_bottleneck") or key.startswith("primal_dual")) else "No (h^t)"
            print(
                f"{key:<20} {r['params']:>8,} | {ev['id_T6']['solve_rate_pct']:>8.2f}% | "
                f"{ev['ood_T6']['solve_rate_pct']:>8.2f}% | {ev['ood_T12']['solve_rate_pct']:>8.2f}% | "
                f"{ev['ood_T24']['solve_rate_pct']:>8.2f}% | {aud:>10}"
            )
    print("=" * 98)


if __name__ == "__main__":
    main()
