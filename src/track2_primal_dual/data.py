"""
Track 2 Benchmark: Constrained N x N Latin-Square CSP with OOD Difficulty Scaling.

Includes the exact ETH Zurich (Oct 2026) "Only Project Once" steelman post-hoc repair baseline:
  - Train split : Easy/Medium masked grids (e.g., 45-65% clues given), trained at T=6 loops.
  - Test OOD    : Hard masked grids (only 28-40% clues given — MUCH deeper global constraint chains!),
                  evaluated at T=6, T=12, and T=24 test-time loops to measure true depth extrapolation!
"""
from __future__ import annotations
import random
import torch
from torch.utils.data import Dataset


def generate_latin_square(rng: random.Random, n: int) -> list[list[int]]:
    """
    Generate a genuinely random n x n Latin Square via randomized backtracking
    (covers ALL isotopy classes, not just the cyclic Z_n class!).
    """
    grid = [[0] * n for _ in range(n)]
    row_used = [set() for _ in range(n)]
    col_used = [set() for _ in range(n)]

    def backtrack(pos: int) -> bool:
        if pos == n * n:
            return True
        r, c = divmod(pos, n)
        cands = [v for v in range(1, n + 1) if v not in row_used[r] and v not in col_used[c]]
        rng.shuffle(cands)
        for v in cands:
            grid[r][c] = v
            row_used[r].add(v)
            col_used[c].add(v)
            if backtrack(pos + 1):
                return True
            row_used[r].remove(v)
            col_used[c].remove(v)
            grid[r][c] = 0
        return False

    backtrack(0)
    return grid


def is_valid_latin_square(grid: list[int], clues: list[int], n: int) -> bool:
    for i in range(n * n):
        if clues[i] > 0 and grid[i] != clues[i]:
            return False
    target = set(range(1, n + 1))
    for r in range(n):
        if set(grid[r * n:(r + 1) * n]) != target:
            return False
    for c in range(n):
        if {grid[r * n + c] for r in range(n)} != target:
            return False
    return True


def only_project_once_repair(logits: torch.Tensor, given_clues: torch.Tensor, n: int) -> torch.Tensor:
    """
    Steelman "Only Project Once" post-hoc greedy projection baseline:
    Takes a 1-pass model's logits, orders blank cells by highest confidence, and greedily
    assigns the highest-logit symbol that doesn't conflict with already-placed row/col symbols
    (falling back to argmax if trapped in a dead-end combinatorial basin!).
    """
    B = logits.size(0)
    probs = torch.softmax(logits, dim=-1).cpu()
    clues_cpu = given_clues.cpu()
    repaired = clues_cpu.clone()

    for b in range(B):
        grid = [repaired[b, i].item() for i in range(n * n)]
        blanks = [i for i in range(n * n) if grid[i] == 0]
        # Sort blank cells by peak confidence (most certain first)
        blanks.sort(key=lambda idx: probs[b, idx].max().item(), reverse=True)
        for idx in blanks:
            r, c = idx // n, idx % n
            used_row = {grid[r * n + cc] for cc in range(n) if grid[r * n + cc] > 0}
            used_col = {grid[rr * n + c] for rr in range(n) if grid[rr * n + c] > 0}
            used = used_row | used_col
            order = torch.argsort(probs[b, idx], descending=True).tolist()
            chosen = order[0] + 1
            for sym0 in order:
                if (sym0 + 1) not in used:
                    chosen = sym0 + 1
                    break
            grid[idx] = chosen
        repaired[b] = torch.tensor(grid, dtype=torch.long)
    return repaired.to(logits.device)


class LatinSquareCSPDataset(Dataset):
    def __init__(self, n_samples: int, seed: int, n: int = 5,
                 min_clue_frac: float = 0.48, max_clue_frac: float = 0.68,
                 exclude_grids: set[tuple[int, ...]] | None = None):
        rng = random.Random(seed)
        self.n = n
        self.samples = []
        self.grid_set: set[tuple[int, ...]] = set()
        total = n * n
        while len(self.samples) < n_samples:
            sq = generate_latin_square(rng, n)
            flat = [sq[r][c] for r in range(n) for c in range(n)]
            key = tuple(flat)
            if exclude_grids is not None and key in exclude_grids:
                continue
            self.grid_set.add(key)
            k_clues = rng.randint(int(total * min_clue_frac), int(total * max_clue_frac))
            keep_idx = set(rng.sample(range(total), k_clues))
            clues = [flat[i] if i in keep_idx else 0 for i in range(total)]
            self.samples.append((clues, flat))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        clues, flat = self.samples[idx]
        return {
            "clues": torch.tensor(clues, dtype=torch.long),
            "target": torch.tensor([v - 1 for v in flat], dtype=torch.long),  # 0..n-1 for CE loss
        }
