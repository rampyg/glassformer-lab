"""
Track 2 — RSI Stage 2 (Exp 03C): GRPO Verifiable-Reward RL + Early-Exit Efficiency.

Why Hard-Bottleneck is uniquely clean for GRPO:
  - Because hidden state h^(t) is severed between loops, every loop transition
    (clues, u^(t), r^(t)) -> action u^(t+1) is 100% Markovian!
  - We sample G=6 stochastic trajectories per unlabeled hard puzzle, score each
    with an exact deterministic reward (solved bonus - loop penalty, or negative
    final violations), compute group-normalized GRPO advantages A_g, and update
    the policy directly with a KL anchor to the frozen reference model — learning
    from BOTH winning (A_g > 0) AND losing (A_g < 0) trajectories!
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
from data import LatinSquareCSPDataset, is_valid_latin_square
from rsi_stage1_selfplay import sample_unlabeled_hard_clues
from train import count_params, eval_csp, train_model


@torch.no_grad()
def eval_with_early_exit(model: AuditableRecursiveSolver, loader: DataLoader, n: int,
                         max_loops: int, device: torch.device) -> dict:
    """Evaluates solve rate AND average loops needed when halting immediately upon 0 violations."""
    model.eval()
    total = 0
    solved = 0
    loops_sum = 0
    rows, cols = model._cell_coords(device)
    pos_vec = model.row_emb(rows) + model.col_emb(cols)

    for batch in loader:
        clues = batch["clues"].to(device)
        B, S = clues.shape
        clue_vec = model.clue_emb(clues) + pos_vec
        u_cur = clues.clone()
        r_cur = torch.zeros(B, S, 3, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        exit_loop = torch.full((B,), max_loops, dtype=torch.long, device=device)

        for t in range(1, max_loops + 1):
            x = clue_vec + model.state_emb(u_cur) + model.viol_proj(r_cur)
            h = x
            for blk in model.blocks:
                h = blk(h)
            logits = model.out_head(model.norm(h))
            pred_sym = logits.argmax(dim=-1) + 1
            u_next = torch.where(clues > 0, clues, pred_sym)
            r_next = deterministic_violation_verifier(u_next, clues, n)

            newly_solved = (~done) & (r_next.sum(dim=(1, 2)) == 0)
            exit_loop = torch.where(newly_solved, torch.full_like(exit_loop, t), exit_loop)
            done = done | newly_solved
            u_cur = torch.where(done.unsqueeze(-1), u_cur, u_next)
            r_cur = torch.where(done.unsqueeze(-1).unsqueeze(-1), r_cur, r_next)
            if done.all():
                break

        solved += done.sum().item()
        loops_sum += exit_loop.sum().item()
        total += B

    return {
        "solve_rate_pct": round(100.0 * solved / total, 2),
        "avg_loops_to_halt": round(loops_sum / total, 2),
    }


def forward_one_step(model: AuditableRecursiveSolver, clues: torch.Tensor,
                     u_cur: torch.Tensor, r_cur: torch.Tensor) -> torch.Tensor:
    rows, cols = model._cell_coords(clues.device)
    clue_vec = model.clue_emb(clues) + model.row_emb(rows) + model.col_emb(cols)
    x = clue_vec + model.state_emb(u_cur) + model.viol_proj(r_cur)
    h = x
    for blk in model.blocks:
        h = blk(h)
    return model.out_head(model.norm(h))  # (B, S, n)


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = 5
    print(f"=== Track 2 — RSI Stage 2 (GRPO Verifiable-Reward RL) on {device} ===")

    easy_train_ds = LatinSquareCSPDataset(24000, seed=42, n=n, min_clue_frac=0.48, max_clue_frac=0.68)
    val_id_ds = LatinSquareCSPDataset(1000, seed=43, n=n, min_clue_frac=0.48, max_clue_frac=0.68, exclude_grids=easy_train_ds.grid_set)
    test_ood_ds = LatinSquareCSPDataset(1000, seed=44, n=n, min_clue_frac=0.28, max_clue_frac=0.40, exclude_grids=easy_train_ds.grid_set | val_id_ds.grid_set)

    easy_loader = DataLoader(easy_train_ds, batch_size=128, shuffle=True)
    id_loader = DataLoader(val_id_ds, batch_size=256)
    ood_loader = DataLoader(test_ood_ds, batch_size=256)

    model = AuditableRecursiveSolver(n=n, dim=96, n_layers=2, n_heads=3, mode="hard_bottleneck")
    print(f"Model: hard_bottleneck_2L ({count_params(model):,} params)\n")

    # 1. Base training on easy puzzles (identical to Stage 1 Round 0)
    t0 = time.time()
    train_model(model, easy_loader, steps=2000, t_train=6, lr=1.5e-3, device=device)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    base_ev = {
        "step": 0,
        "id_T6": eval_csp(model, id_loader, n, 6, device)["solve_rate_pct"],
        "ood_T6": eval_with_early_exit(model, ood_loader, n, 6, device),
        "ood_T12": eval_with_early_exit(model, ood_loader, n, 12, device),
        "ood_T24": eval_with_early_exit(model, ood_loader, n, 24, device),
    }
    print(
        f"[Base Step 0] ID T=6: {base_ev['id_T6']:5.2f}% | "
        f"OOD T=6: {base_ev['ood_T6']['solve_rate_pct']:5.2f}% ({base_ev['ood_T6']['avg_loops_to_halt']}L) | "
        f"T=12: {base_ev['ood_T12']['solve_rate_pct']:5.2f}% ({base_ev['ood_T12']['avg_loops_to_halt']}L) | "
        f"T=24: {base_ev['ood_T24']['solve_rate_pct']:5.2f}% ({base_ev['ood_T24']['avg_loops_to_halt']}L)"
    )

    # 2. GRPO RL Loop on UNLABELED Hard Sparse Puzzles (G=6 rollouts per puzzle, T_rl=10 loops)
    unlabeled_pool = sample_unlabeled_hard_clues(8000, seed=777, n=n)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.01)

    G = 6               # Group size per puzzle
    B_puzzles = 32      # Puzzles per GRPO step -> 192 trajectories/step
    T_rl = 10           # Rollout horizon
    kl_beta = 0.04      # KL anchor to frozen reference policy
    temp = 0.55
    grpo_steps = 180
    history = [base_ev]

    t_rl0 = time.time()
    rng = random.Random(99)

    for step in range(1, grpo_steps + 1):
        batch_clues_list = [rng.choice(unlabeled_pool) for _ in range(B_puzzles)]
        # Repeat each puzzle G times: (B_puzzles * G, S)
        clues_g = torch.tensor(batch_clues_list, dtype=torch.long, device=device).repeat_interleave(G, dim=0)
        BG, S = clues_g.shape
        blank_mask = (clues_g == 0).float()

        # Phase A: No-grad stochastic rollout collection (records Markovian states & actions)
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
                act = torch.multinomial(probs.view(-1, n), 1).view(BG, S)  # 0..n-1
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

            # Exact Verifiable Reward: +1.0 - 0.03*(t*-1) if solved, else -0.05 * final_violations
            final_viols = r_cur.sum(dim=(1, 2))
            rewards = torch.where(
                done,
                1.0 - 0.03 * (solved_step - 1.0),
                -0.05 * final_viols,
            )  # (BG,)
            # Group-relative normalization (GRPO!)
            r_grp = rewards.view(B_puzzles, G)
            adv = ((r_grp - r_grp.mean(dim=1, keepdim=True)) / (r_grp.std(dim=1, keepdim=True) + 1e-5)).view(BG)
            adv = adv.clamp(-3.0, 3.0)

        # Phase B: Markovian GRPO policy-gradient update (flat memory, zero BPTT!)
        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)
        valid_steps = 0

        for t_idx in range(T_rl):
            act_mask = active_masks[t_idx]  # (BG,)
            if act_mask.sum().item() == 0:
                continue
            valid_steps += 1
            logits = forward_one_step(model, clues_g, states_u[t_idx], states_r[t_idx])
            # Match rollout sampling temperature for exact on-policy log-probabilities
            log_probs = F.log_softmax(logits / temp, dim=-1)
            chosen_lp = log_probs.gather(-1, actions_a[t_idx].unsqueeze(-1)).squeeze(-1)  # (BG, S)
            seq_lp = (chosen_lp * blank_mask).sum(dim=-1) / blank_mask.sum(dim=-1).clamp(min=1.0)

            with torch.no_grad():
                ref_logits = forward_one_step(ref_model, clues_g, states_u[t_idx], states_r[t_idx])
                ref_lp = F.log_softmax(ref_logits / temp, dim=-1)

            # Exact differentiable reverse KL: D_KL(pi_theta || pi_ref)
            kl = (log_probs.exp() * (log_probs - ref_lp)).sum(dim=-1)  # (BG, S)
            seq_kl = (kl * blank_mask).sum(dim=-1) / blank_mask.sum(dim=-1).clamp(min=1.0)

            step_obj = -(adv * seq_lp) + kl_beta * seq_kl
            step_loss = (step_obj * act_mask).sum() / act_mask.sum().clamp(min=1.0)
            total_loss = total_loss + step_loss

        if valid_steps > 0:
            (total_loss / valid_steps).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % 60 == 0:
            ev = {
                "step": step,
                "mean_batch_reward": round(rewards.mean().item(), 3),
                "id_T6": eval_csp(model, id_loader, n, 6, device)["solve_rate_pct"],
                "ood_T6": eval_with_early_exit(model, ood_loader, n, 6, device),
                "ood_T12": eval_with_early_exit(model, ood_loader, n, 12, device),
                "ood_T24": eval_with_early_exit(model, ood_loader, n, 24, device),
                "elapsed_sec": round(time.time() - t_rl0, 1),
            }
            history.append(ev)
            print(
                f"[GRPO Step {step:3d}] R={ev['mean_batch_reward']:+.3f} | ID T=6: {ev['id_T6']:5.2f}% | "
                f"OOD T=6: {ev['ood_T6']['solve_rate_pct']:5.2f}% ({ev['ood_T6']['avg_loops_to_halt']}L) | "
                f"T=12: {ev['ood_T12']['solve_rate_pct']:5.2f}% ({ev['ood_T12']['avg_loops_to_halt']}L) | "
                f"T=24: {ev['ood_T24']['solve_rate_pct']:5.2f}% ({ev['ood_T24']['avg_loops_to_halt']}L) ({ev['elapsed_sec']}s)"
            )

    out_dir = Path(__file__).resolve().parents[2] / "experiments" / "exp03c_rsi_stage2_grpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps({"history": history}, indent=2))
    print(f"\nSaved RSI Stage 2 (GRPO) curve to: {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
