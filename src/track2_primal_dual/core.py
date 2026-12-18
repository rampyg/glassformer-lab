"""
Track 2 Core Scientific Architecture (~165 lines):
  Auditable Primal-Dual Recursive Transformer (Unified Survivor A + Survivor B)

Compares 4 models inside ONE minimal harness on constrained combinatorial reasoning
(N x N Latin-Square / Sudoku-style constraint satisfaction):
  1. NonRecursiveBaseline         : 1-pass Transformer (+ optional Only Project Once post-hoc repair)
  2. UnbottleneckedRecursive      : Weight-tied loops passing hidden state h^(t) + (u^(t), r^(t))
  3. HardBottleneckRecursive      : SEVERS h^(t) between loops! 100% causally faithful Markovian state (u^(t), r^(t))
  4. PrimalDualBottleneckRecursive: SEVERS h^(t) AND tracks explicit Lagrange multipliers lambda^(t)
                                    updated via Optimistic Dual Ascent on persistent rule violations r^(t)!

PI AUDIT TARGET — Do NOT run training until PI completes the plain-English walkthrough & checklist.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        return (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class BidirectionalBlock(nn.Module):
    """Full self-attention across all N*N grid cells (non-causal, since constraints are global!)."""

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim, bias=False),
            nn.SiLU(),
            nn.Linear(2 * dim, dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


def deterministic_violation_verifier(grid_pred: torch.Tensor, given_clues: torch.Tensor, n: int) -> torch.Tensor:
    """
    EXACT, DETERMINISTIC Constraint Verifier (0% neural, runs vectorized on GPU!).
    Inputs:
      - grid_pred   : (B, n*n) predicted integers in {1..n}
      - given_clues : (B, n*n) integers in {0..n} where 0 = blank, 1..n = fixed clue
    Returns:
      - r : (B, n*n, 3) exact per-cell violation counts:
            [row_duplicate_count, col_duplicate_count, clue_mismatch_flag]
    """
    B = grid_pred.size(0)
    g = grid_pred.view(B, n, n)  # (B, n, n)
    # Row duplicates: compare cell (r, c) against all cells (r, c') in same row
    row_eq = (g.unsqueeze(3) == g.unsqueeze(2)).float()  # (B, n, n, n)
    row_dup = (row_eq.sum(dim=-1) - 1.0).clamp(min=0.0)  # (B, n, n)
    # Column duplicates: compare cell (r, c) against all cells (r', c) in same col
    col_eq = (g.unsqueeze(2) == g.unsqueeze(1)).float()  # (B, n, n, n)
    col_dup = (col_eq.sum(dim=1) - 1.0).clamp(min=0.0)   # (B, n, n)
    # Clue violation: 1.0 if a fixed clue was overwritten with the wrong number
    clues_2d = given_clues.view(B, n, n)
    clue_err = ((clues_2d > 0) & (g != clues_2d)).float()
    return torch.stack([row_dup, col_dup, clue_err], dim=-1).view(B, n * n, 3)


class AuditableRecursiveSolver(nn.Module):
    """
    Unified Track 2 Model supporting all 4 scientific ablations via `mode`:
      - "non_recursive" : 1 pass (deep stack, matched params/FLOPs baseline)
      - "unbottlenecked": weight-tied recursive loops carrying continuous hidden state h^(t)
      - "hard_bottleneck": severs h^(t) between loops -> 100% causally faithful (u^(t), r^(t))
      - "primal_dual"   : severs h^(t) + maintains explicit dual multipliers lambda^(t) via
                          Optimistic Dual Ascent on persistent rule violations r^(t)!
    """

    def __init__(self, n: int = 5, dim: int = 96, n_layers: int = 2, n_heads: int = 3,
                 mode: str = "primal_dual", dual_lr: float = 0.5, dual_optimism: float = 0.25):
        super().__init__()
        assert mode in ("non_recursive", "unbottlenecked", "hard_bottleneck", "primal_dual")
        self.n = n
        self.mode = mode
        self.dual_lr = dual_lr
        self.dual_optimism = dual_optimism

        # Value embeddings: 0 = blank, 1..n = symbols
        self.clue_emb = nn.Embedding(n + 1, dim)
        self.row_emb = nn.Embedding(n, dim)
        self.col_emb = nn.Embedding(n, dim)
        # Only instantiate recursive/dual projections when actually used by `mode`
        self.state_emb = nn.Embedding(n + 1, dim) if mode != "non_recursive" else None
        self.viol_proj = nn.Linear(3, dim) if mode != "non_recursive" else None
        self.dual_proj = nn.Linear(3, dim) if mode == "primal_dual" else None

        self.blocks = nn.ModuleList([BidirectionalBlock(dim, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.out_head = nn.Linear(dim, n)  # Predicts logits for symbols 1..n (index 0..n-1)

    def _cell_coords(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.arange(self.n * self.n, device=device)
        return (idx // self.n).unsqueeze(0), (idx % self.n).unsqueeze(0)

    def forward(self, given_clues: torch.Tensor, n_loops: int = 6) -> dict:
        """
        given_clues: (B, n*n) with 0 for blank cells, 1..n for fixed clues.
        Returns all per-loop logits (for deep supervision) plus auditable traces (u^(t), r^(t), lambda^(t)).
        """
        B, S = given_clues.shape
        device = given_clues.device
        rows, cols = self._cell_coords(device)
        pos_vec = self.row_emb(rows) + self.col_emb(cols)     # (1, S, D)
        clue_vec = self.clue_emb(given_clues) + pos_vec       # (B, S, D)

        # Explicit discrete candidate state u^(0) starts from the given clues (0 where blank)
        u_cur = given_clues.clone()                           # (B, S)
        r_cur = torch.zeros(B, S, 3, device=device)           # (B, S, 3) exact violations
        lam_cur = torch.zeros(B, S, 3, device=device)         # (B, S, 3) dual multipliers >= 0
        lam_prev = torch.zeros_like(lam_cur)
        h_carry = torch.zeros(B, S, self.clue_emb.embedding_dim, device=device)

        steps = 1 if self.mode == "non_recursive" else n_loops
        all_logits = []
        trace_violations = []
        trace_duals = []

        for _t in range(steps):
            # Construct loop input strictly according to the causal bottleneck rule:
            x = clue_vec
            if self.mode != "non_recursive":
                x = x + self.state_emb(u_cur) + self.viol_proj(r_cur)
            if self.mode == "unbottlenecked":
                # Continuous latent carry-over (high capacity, NOT causally auditable!)
                x = x + h_carry
            elif self.mode == "primal_dual":
                # Optimistic Extragradient Dual Lookahead: lambda_tilde = lambda_t + alpha*(lambda_t - lambda_{t-1})
                lam_tilde = (lam_cur + self.dual_optimism * (lam_cur - lam_prev)).clamp(0.0, 5.0)
                x = x + self.dual_proj(lam_tilde)
            # Note: in "hard_bottleneck" & "primal_dual", h_carry is NEVER read! (100% Markovian & auditable!)

            h = x
            for blk in self.blocks:
                h = blk(h)
            h_norm = self.norm(h)
            logits = self.out_head(h_norm)  # (B, S, n)
            all_logits.append(logits)

            # 1-step truncated BPTT (flat 8 GB VRAM!): detach discrete candidate u^(t+1)
            with torch.no_grad():
                pred_sym = logits.argmax(dim=-1) + 1  # {1..n}
                # Hard clue projection: fixed clues cannot be overwritten in state u^(t+1)
                u_next = torch.where(given_clues > 0, given_clues, pred_sym)
                r_next = deterministic_violation_verifier(u_next, given_clues, self.n)
                # Explicit Dual Ascent: persistent violations build up higher multiplier pressure lambda!
                lam_next = (lam_cur + self.dual_lr * r_next).clamp(0.0, 5.0)
                # Reset dual pressure cleanly on cells that have reached 0 violations
                lam_next = torch.where(r_next == 0.0, lam_next * 0.5, lam_next)

                trace_violations.append(r_next.sum(dim=(1, 2)).mean().item())
                trace_duals.append(lam_next.mean().item())

                u_cur = u_next
                r_cur = r_next
                lam_prev = lam_cur
                lam_cur = lam_next

            # Detach h_carry for flat VRAM in unbottlenecked mode as well (fair 1-step BPTT parity!)
            h_carry = h_norm.detach()

        return {
            "all_logits": all_logits,
            "final_logits": all_logits[-1],
            "final_grid": u_cur,
            "final_violations": r_cur,
            "trace_violations": trace_violations,
            "trace_duals": trace_duals,
        }
