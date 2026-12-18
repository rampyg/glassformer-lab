"""
Track 2 — RSI Stage 3 (Exp 03D): Karpathy `autoresearch`-Style Automated Keep/Revert Loop.

Discipline (ZERO test-set leakage!):
  - Trains ONE shared Base model (`hard_bottleneck_2L`, 151K params) on easy puzzles.
  - Evaluates 5 automated candidate RSI recipes STRICTLY on a separate `val_hard_ood`
    validation split (500 puzzles, seed=555), keeping ONLY recipes that beat the current
    best validation score and reverting losers!
  - Only ONCE at the very end, evaluates the winning champion on the UNTOUCHED
    1,000-puzzle `test_ood` benchmark (seed=44) for an honest, leak-free final score.
"""
from __future__ import annotations
import copy
import json
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import AuditableRecursiveSolver, deterministic_violation_verifier
from data import LatinSquareCSPDataset
from rsi_stage1_selfplay import PairDataset, sample_unlabeled_hard_clues, self_play_discover
from rsi_stage2_grpo import eval_with_early_exit, forward_one_step
from train import count_params, eval_csp, train_model


def run_grpo_recipe(
    base_model: AuditableRecursiveSolver,
    unlabeled_pool: list[list[int]],
    easy_samples: list[tuple[list[int], list[int]]],
    cfg: dict,
    n: int,
    device: torch.device,
) -> tuple[AuditableRecursiveSolver, float]:
    t0 = time.time()
    model = copy.deepcopy(base_model).to(device)
    ref_model = copy.deepcopy(base_model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Optional Stage 1 self-play warm-start (tests Hybrid RSI #1 + #2!)
    if cfg.get("selfplay_warmstart", False):
        verified = self_play_discover(model, unlabeled_pool[:3000], n, device, n_loops=24, rollouts=4, temp=0.45)
        if verified:
            rng_sp = random.Random(123)
            replay = rng_sp.sample(easy_samples, min(len(verified), len(easy_samples)))
            sp_loader = DataLoader(PairDataset(verified + replay), batch_size=128, shuffle=True)
            train_model(model, sp_loader, steps=500, t_train=8, lr=4e-4, device=device)

    G = cfg["G"]
    B_puzzles = cfg["B_puzzles"]
    T_rl = cfg["T_rl"]
    kl_beta = cfg["kl_beta"]
    temp = cfg["temp"]
    loop_pen = cfg["loop_pen"]
    steps = cfg["steps"]

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=cfg["lr"] * 0.15)
        if cfg.get("cosine", False) else None
    )
    rng = random.Random(cfg.get("seed", 99))

    for _step in range(1, steps + 1):
        batch_clues = [rng.choice(unlabeled_pool) for _ in range(B_puzzles)]
        clues_g = torch.tensor(batch_clues, dtype=torch.long, device=device).repeat_interleave(G, dim=0)
        BG, S = clues_g.shape
        blank_mask = (clues_g == 0).float()

        model.eval()
        states_u, states_r, actions_a, active_masks = [], [], [], []
        u_cur = clues_g.clone()
        r_cur = torch.zeros(BG, S, 3, device=device)
        solved_step = torch.full((BG,), T_rl + 1, dtype=torch.float, device=device)
        done = torch.zeros(BG, dtype=torch.bool, device=device)

        with torch.no_grad():
            for t in range(1, T_rl + 1):
                logits = forward_one_step(model, clues_g, u_cur, r_cur)
                probs = F.softmax(logits / temp, dim=-1)
                act = torch.multinomial(probs.view(-1, n), 1).view(BG, S)
                states_u.append(u_cur.clone())
                states_r.append(r_cur.clone())
                actions_a.append(act.clone())
                active_masks.append((~done).float())

                u_next = torch.where(clues_g > 0, clues_g, act + 1)
                r_next = deterministic_violation_verifier(u_next, clues_g, n)
                newly_done = (~done) & (r_next.sum(dim=(1, 2)) == 0)
                solved_step = torch.where(newly_done, torch.full_like(solved_step, float(t)), solved_step)
                done = done | newly_done
                u_cur = torch.where(done.unsqueeze(-1), u_cur, u_next)
                r_cur = torch.where(done.unsqueeze(-1).unsqueeze(-1), r_cur, r_next)

            final_viols = r_cur.sum(dim=(1, 2))
            rewards = torch.where(done, 1.0 - loop_pen * (solved_step - 1.0), -0.05 * final_viols)
            r_grp = rewards.view(B_puzzles, G)
            adv = ((r_grp - r_grp.mean(dim=1, keepdim=True)) / (r_grp.std(dim=1, keepdim=True) + 1e-5)).view(BG).clamp(-3.0, 3.0)

        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)
        valid_steps = 0
        for t_idx in range(T_rl):
            am = active_masks[t_idx]
            if am.sum().item() == 0:
                continue
            valid_steps += 1
            logits = forward_one_step(model, clues_g, states_u[t_idx], states_r[t_idx])
            lp = F.log_softmax(logits / temp, dim=-1)
            chosen_lp = lp.gather(-1, actions_a[t_idx].unsqueeze(-1)).squeeze(-1)
            seq_lp = (chosen_lp * blank_mask).sum(dim=-1) / blank_mask.sum(dim=-1).clamp(min=1.0)
            with torch.no_grad():
                ref_lp = F.log_softmax(forward_one_step(ref_model, clues_g, states_u[t_idx], states_r[t_idx]) / temp, dim=-1)
            kl = ((lp.exp() * (lp - ref_lp)).sum(dim=-1) * blank_mask).sum(dim=-1) / blank_mask.sum(dim=-1).clamp(min=1.0)
            total_loss = total_loss + ((-(adv * seq_lp) + kl_beta * kl) * am).sum() / am.sum().clamp(min=1.0)

        if valid_steps > 0:
            (total_loss / valid_steps).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()

    return model, round(time.time() - t0, 1)


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = 5
    print(f"=== Track 2 — RSI Stage 3 (Autoresearch Keep/Revert Loop) on {device} ===")

    easy_train_ds = LatinSquareCSPDataset(24000, seed=42, n=n, min_clue_frac=0.48, max_clue_frac=0.68)
    val_id_ds = LatinSquareCSPDataset(1000, seed=43, n=n, min_clue_frac=0.48, max_clue_frac=0.68, exclude_grids=easy_train_ds.grid_set)
    # SEPARATE validation split for autoresearch selection (zero leakage into test_ood!)
    seen = easy_train_ds.grid_set | val_id_ds.grid_set
    val_hard_ds = LatinSquareCSPDataset(500, seed=555, n=n, min_clue_frac=0.28, max_clue_frac=0.40, exclude_grids=seen)
    test_ood_ds = LatinSquareCSPDataset(1000, seed=44, n=n, min_clue_frac=0.28, max_clue_frac=0.40, exclude_grids=seen | val_hard_ds.grid_set)

    easy_loader = DataLoader(easy_train_ds, batch_size=128, shuffle=True)
    id_loader = DataLoader(val_id_ds, batch_size=256)
    val_hard_loader = DataLoader(val_hard_ds, batch_size=256)
    test_ood_loader = DataLoader(test_ood_ds, batch_size=256)

    base_model = AuditableRecursiveSolver(n=n, dim=96, n_layers=2, n_heads=3, mode="hard_bottleneck")
    print(f"Training shared base hard_bottleneck_2L ({count_params(base_model):,} params)...")
    train_model(base_model, easy_loader, steps=2000, t_train=6, lr=1.5e-3, device=device)
    unlabeled_pool = sample_unlabeled_hard_clues(8000, seed=777, n=n)

    candidates = [
        {"name": "C0_stage2_baseline", "steps": 180, "lr": 1.5e-4, "kl_beta": 0.04, "temp": 0.55, "T_rl": 10, "G": 6, "B_puzzles": 32, "loop_pen": 0.03, "cosine": False, "selfplay_warmstart": False},
        {"name": "C1_longer_lowtemp",  "steps": 340, "lr": 1.2e-4, "kl_beta": 0.03, "temp": 0.45, "T_rl": 12, "G": 6, "B_puzzles": 32, "loop_pen": 0.025, "cosine": True, "selfplay_warmstart": False},
        {"name": "C2_wide_explore",    "steps": 340, "lr": 1.8e-4, "kl_beta": 0.02, "temp": 0.65, "T_rl": 12, "G": 8, "B_puzzles": 24, "loop_pen": 0.02, "cosine": True, "selfplay_warmstart": False},
        {"name": "C3_deep_horizon",    "steps": 400, "lr": 2.0e-4, "kl_beta": 0.025, "temp": 0.55, "T_rl": 14, "G": 6, "B_puzzles": 32, "loop_pen": 0.02, "cosine": True, "selfplay_warmstart": False},
        {"name": "C4_hybrid_sp_grpo",  "steps": 300, "lr": 1.5e-4, "kl_beta": 0.03, "temp": 0.50, "T_rl": 12, "G": 6, "B_puzzles": 32, "loop_pen": 0.02, "cosine": True, "selfplay_warmstart": True},
    ]

    best_val_score = -1.0
    best_model = None
    best_name = None
    log = []

    print("\nRunning Automated Keep/Revert Search (evaluated strictly on val_hard_ood, seed=555):")
    for cfg in candidates:
        m, sec = run_grpo_recipe(base_model, unlabeled_pool, easy_train_ds.samples, cfg, n, device)
        val_t24 = eval_with_early_exit(m, val_hard_loader, n, 24, device)
        val_id = eval_csp(m, id_loader, n, 6, device)["solve_rate_pct"]
        score = val_t24["solve_rate_pct"]
        decision = "KEEP" if score > best_val_score else "REVERT"
        if decision == "KEEP":
            best_val_score = score
            best_model = m
            best_name = cfg["name"]
        entry = {
            "name": cfg["name"],
            "sec": sec,
            "val_id_T6": val_id,
            "val_hard_T24": val_t24["solve_rate_pct"],
            "val_avg_loops": val_t24["avg_loops_to_halt"],
            "decision": decision,
        }
        log.append(entry)
        print(
            f"  [{decision:<6}] {cfg['name']:<20} | Val Hard T=24: {val_t24['solve_rate_pct']:5.2f}% "
            f"({val_t24['avg_loops_to_halt']:4.2f}L) | Val ID: {val_id:5.2f}% ({sec}s)"
        )

    # Final ONE-TIME evaluation of the winning champion on the UNTOUCHED held-out test_ood (seed=44)
    final_test = {
        "champion": best_name,
        "id_T6": eval_csp(best_model, id_loader, n, 6, device)["solve_rate_pct"],
        "ood_T6": eval_with_early_exit(best_model, test_ood_loader, n, 6, device),
        "ood_T12": eval_with_early_exit(best_model, test_ood_loader, n, 12, device),
        "ood_T24": eval_with_early_exit(best_model, test_ood_loader, n, 24, device),
    }

    out_dir = Path(__file__).resolve().parents[2] / "experiments" / "exp03d_rsi_stage3_autoresearch"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps({"search_log": log, "final_untouched_test": final_test}, indent=2))

    print("\n" + "=" * 88)
    print(f"CHAMPION ({best_name}) ON UNTOUCHED HELD-OUT TEST SET (1,000 Hard Sparse OOD Puzzles):")
    print(
        f"  ID T=6: {final_test['id_T6']:.2f}% | "
        f"OOD T=6: {final_test['ood_T6']['solve_rate_pct']:.2f}% ({final_test['ood_T6']['avg_loops_to_halt']}L) | "
        f"OOD T=12: {final_test['ood_T12']['solve_rate_pct']:.2f}% ({final_test['ood_T12']['avg_loops_to_halt']}L) | "
        f"OOD T=24: {final_test['ood_T24']['solve_rate_pct']:.2f}% ({final_test['ood_T24']['avg_loops_to_halt']}L)"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()
