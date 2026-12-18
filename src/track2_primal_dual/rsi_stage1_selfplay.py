"""
Track 2 — RSI Stage 1 (Exp 03B): Verifier-Filtered Self-Play (STaR-Style Bootstrapping).

Tests whether our 100%-auditable Hard-Bottleneck 2L GlassFormer (151K params) can
recursively self-improve on Hard Sparse OOD 5x5 Latin Squares (28%-40% clues) with
ZERO new ground-truth labels:

  - Round 0 : Train on easy/medium labeled puzzles (48%-68% clues, T=6 loops).
  - Round 1..3 (RSI):
      1. Sample 4,000 UNLABELED hard sparse puzzles (28%-40% clues).
      2. Run current model at T=24 loops (with K=4 stochastic rollouts per puzzle) to search for valid grids.
      3. Filter STRICTLY with our exact deterministic verifier (`is_valid_latin_square`) — 0% wrong answers kept!
      4. Fine-tune on 50% self-discovered verified hard solutions + 50% original easy replay (prevents forgetting).
      5. Evaluate on the UNTOUCHED held-out 1,000-puzzle Hard Sparse OOD test set at T=6, 12, 24!
"""
from __future__ import annotations
import json
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import AuditableRecursiveSolver, deterministic_violation_verifier
from data import LatinSquareCSPDataset, generate_latin_square, is_valid_latin_square
from train import count_params, eval_csp, train_model


class PairDataset(Dataset):
    def __init__(self, pairs: list[tuple[list[int], list[int]]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        clues, flat = self.pairs[idx]
        return {
            "clues": torch.tensor(clues, dtype=torch.long),
            "target": torch.tensor([v - 1 for v in flat], dtype=torch.long),
        }


def sample_unlabeled_hard_clues(n_puzzles: int, seed: int, n: int = 5) -> list[list[int]]:
    """Generates hard sparse puzzles (28%-40% clues) and DISCARDS the ground-truth solutions."""
    rng = random.Random(seed)
    total = n * n
    out = []
    for _ in range(n_puzzles):
        sq = generate_latin_square(rng, n)
        flat = [sq[r][c] for r in range(n) for c in range(n)]
        k_clues = rng.randint(int(total * 0.28), int(total * 0.40))
        keep = set(rng.sample(range(total), k_clues))
        out.append([flat[i] if i in keep else 0 for i in range(total)])
    return out


@torch.no_grad()
def self_play_discover(
    model: AuditableRecursiveSolver,
    unlabeled_clues: list[list[int]],
    n: int,
    device: torch.device,
    n_loops: int = 24,
    rollouts: int = 4,
    temp: float = 0.45,
) -> list[tuple[list[int], list[int]]]:
    """
    Runs Hard-Bottleneck model on unlabeled hard puzzles using K stochastic rollouts
    (temperature sampling on early loops, greedy on final loops) and keeps ONLY
    100%-verifier-certified valid Latin Squares.
    """
    model.eval()
    discovered: dict[tuple[int, ...], list[int]] = {}
    batch_size = 256
    S = n * n
    rows, cols = model._cell_coords(device)
    pos_vec = model.row_emb(rows) + model.col_emb(cols)

    for start in range(0, len(unlabeled_clues), batch_size):
        chunk = unlabeled_clues[start:start + batch_size]
        clues_t = torch.tensor(chunk, dtype=torch.long, device=device)  # (B, S)
        B = clues_t.size(0)
        clue_vec = model.clue_emb(clues_t) + pos_vec

        for r_idx in range(rollouts):
            u_cur = clues_t.clone()
            r_cur = torch.zeros(B, S, 3, device=device)
            use_sample = (r_idx > 0)  # rollout 0 = pure greedy; rollouts 1..K-1 = stochastic exploration
            for t in range(n_loops):
                x = clue_vec + model.state_emb(u_cur) + model.viol_proj(r_cur)
                h = x
                for blk in model.blocks:
                    h = blk(h)
                logits = model.out_head(model.norm(h))  # (B, S, n)

                # Sample only on first half of loops for exploration, then greedy refine!
                if use_sample and t < n_loops // 2:
                    probs = F.softmax(logits / temp, dim=-1)
                    pred_sym = torch.multinomial(probs.view(-1, n), 1).view(B, S) + 1
                else:
                    pred_sym = logits.argmax(dim=-1) + 1

                u_next = torch.where(clues_t > 0, clues_t, pred_sym)
                r_next = deterministic_violation_verifier(u_next, clues_t, n)
                u_cur, r_cur = u_next, r_next

            # Exact deterministic verifier filter — 0% invalid answers allowed!
            grids_cpu = u_cur.cpu().tolist()
            for c_list, g_list in zip(chunk, grids_cpu):
                key = tuple(c_list)
                if key not in discovered and is_valid_latin_square(g_list, c_list, n):
                    discovered[key] = g_list

    return [(list(k), v) for k, v in discovered.items()]


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = 5
    print(f"=== Track 2 — RSI Stage 1 (Verifier-Filtered Self-Play) on {device} ===")

    # Fixed datasets: Easy train, Easy ID val, and UNTOUCHED Hard Sparse OOD Test Set
    easy_train_ds = LatinSquareCSPDataset(24000, seed=42, n=n, min_clue_frac=0.48, max_clue_frac=0.68)
    val_id_ds = LatinSquareCSPDataset(1000, seed=43, n=n, min_clue_frac=0.48, max_clue_frac=0.68, exclude_grids=easy_train_ds.grid_set)
    test_ood_ds = LatinSquareCSPDataset(1000, seed=44, n=n, min_clue_frac=0.28, max_clue_frac=0.40, exclude_grids=easy_train_ds.grid_set | val_id_ds.grid_set)

    easy_loader = DataLoader(easy_train_ds, batch_size=128, shuffle=True)
    id_loader = DataLoader(val_id_ds, batch_size=256)
    ood_loader = DataLoader(test_ood_ds, batch_size=256)

    model = AuditableRecursiveSolver(n=n, dim=96, n_layers=2, n_heads=3, mode="hard_bottleneck")
    print(f"Model: hard_bottleneck_2L ({count_params(model):,} params, 100% causally auditable)\n")

    history = []

    # Round 0: Supervised base training on EASY puzzles only
    t0 = time.time()
    train_model(model, easy_loader, steps=2000, t_train=6, lr=1.5e-3, device=device)
    r0_metrics = {
        "round": 0,
        "discovered_verified_hard": 0,
        "discovery_rate_pct": 0.0,
        "id_T6": eval_csp(model, id_loader, n, 6, device)["solve_rate_pct"],
        "ood_T6": eval_csp(model, ood_loader, n, 6, device)["solve_rate_pct"],
        "ood_T12": eval_csp(model, ood_loader, n, 12, device)["solve_rate_pct"],
        "ood_T24": eval_csp(model, ood_loader, n, 24, device)["solve_rate_pct"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    history.append(r0_metrics)
    print(
        f"[Round 0 Base] ID T=6: {r0_metrics['id_T6']:5.2f}% | "
        f"OOD T=6: {r0_metrics['ood_T6']:5.2f}% | T=12: {r0_metrics['ood_T12']:5.2f}% | T=24: {r0_metrics['ood_T24']:5.2f}%"
    )

    # RSI Rounds 1..3: Zero new human labels — self-play + deterministic verifier + replay fine-tuning!
    accumulated_hard: list[tuple[list[int], list[int]]] = []
    for rnd in range(1, 4):
        tr = time.time()
        unlabeled_pool = sample_unlabeled_hard_clues(4000, seed=1000 + rnd * 100, n=n)
        new_verified = self_play_discover(model, unlabeled_pool, n, device, n_loops=24, rollouts=4, temp=0.45)
        accumulated_hard.extend(new_verified)
        disc_rate = round(100.0 * len(new_verified) / len(unlabeled_pool), 2)

        # Mix 50% self-discovered verified hard solutions + 50% original easy replay
        if not accumulated_hard:
            print(f"[RSI Round {rnd}] No verified solutions discovered; skipping fine-tune.")
            continue
        rng = random.Random(500 + rnd)
        easy_replay = rng.sample(easy_train_ds.samples, min(len(accumulated_hard), len(easy_train_ds.samples)))
        mixed_ds = PairDataset(accumulated_hard + easy_replay)
        mixed_loader = DataLoader(mixed_ds, batch_size=128, shuffle=True)

        # Fine-tune at gentle LR so model absorbs hard multi-step deductions without forgetting easy rules
        train_model(model, mixed_loader, steps=800, t_train=8, lr=5e-4, device=device)

        rm = {
            "round": rnd,
            "discovered_verified_hard": len(new_verified),
            "total_self_play_bank": len(accumulated_hard),
            "discovery_rate_pct": disc_rate,
            "id_T6": eval_csp(model, id_loader, n, 6, device)["solve_rate_pct"],
            "ood_T6": eval_csp(model, ood_loader, n, 6, device)["solve_rate_pct"],
            "ood_T12": eval_csp(model, ood_loader, n, 12, device)["solve_rate_pct"],
            "ood_T24": eval_csp(model, ood_loader, n, 24, device)["solve_rate_pct"],
            "elapsed_sec": round(time.time() - tr, 1),
        }
        history.append(rm)
        print(
            f"[RSI Round {rnd}] Discovered: {len(new_verified)}/4000 ({disc_rate:5.1f}%) | "
            f"ID T=6: {rm['id_T6']:5.2f}% | OOD T=6: {rm['ood_T6']:5.2f}% | "
            f"T=12: {rm['ood_T12']:5.2f}% | T=24: {rm['ood_T24']:5.2f}% ({rm['elapsed_sec']}s)"
        )

    out_dir = Path(__file__).resolve().parents[2] / "experiments" / "exp03b_rsi_stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps({"history": history}, indent=2))
    print(f"\nSaved RSI Stage 1 curve to: {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
