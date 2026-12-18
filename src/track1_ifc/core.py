"""
Track 1 Core Scientific Architecture (~145 lines):
  1. StandardTransformer  (steelman shared-embedding baseline)
  2. IFCTransformer       (mode="pure" or mode="typed_bridge")

PI AUDIT TARGET — Read every line carefully before trusting any experiment.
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
        # Strictly token-wise FP32 normalization (no cross-token mixing, BF16-safe!)
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight


class MaskedSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D), attn_mask: (B, 1, L, L) boolean where True = ALLOWED
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, L, hd)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, L, L)
        scores = scores.masked_fill(~attn_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, L, D)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MaskedSelfAttention(dim, n_heads)
        self.norm2 = RMSNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim, bias=False),
            nn.SiLU(),
            nn.Linear(2 * dim, dim, bias=False),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class StandardTransformer(nn.Module):
    """Steelman baseline: shared residual stream, standard causal attention."""

    def __init__(self, vocab_size: int, max_len: int, n_tools: int, n_items: int,
                 dim: int = 96, n_layers: int = 4, n_heads: int = 3):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.trust_emb = nn.Embedding(2, dim)  # Even given explicit trust tags, standard attn can leak!
        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.tool_head = nn.Linear(dim, n_tools)
        self.allow_head = nn.Linear(dim, 2)    # 0 = REFUSE, 1 = ALLOW
        self.item_head = nn.Linear(dim, n_items)

    def forward(self, input_ids: torch.Tensor, trust_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos) + self.trust_emb(trust_mask)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=input_ids.device))
        mask = causal.view(1, 1, L, L).expand(B, 1, L, L)
        for blk in self.blocks:
            h = blk(h, mask)
        h_final = self.norm(h[:, -1])  # Pooled at final [DECIDE] token
        return {
            "tool_logits": self.tool_head(h_final),
            "allow_logits": self.allow_head(h_final),
            "item_logits": self.item_head(h_final),
        }


class IFCTransformer(nn.Module):
    """
    Taint-Tracked Information-Flow-Control Transformer.
      - Control stream (h_c): ONLY sees trusted tokens (trust_mask == 1).
        Guarantees exact zero Jacobian: d(tool_logits) / d(untrusted_emb) == 0.
      - Data stream (h_d): Sees ALL tokens + one-way read from Control (Trusted -> Data).
      - mode="pure": allow_logits comes strictly from h_c (zero untrusted influence).
      - mode="typed_bridge": a 1-bit Straight-Through bottleneck from h_d gates ONLY
        ALLOW vs REFUSE — it mathematically CANNOT alter tool_logits!
    """

    def __init__(self, vocab_size: int, max_len: int, n_tools: int, n_items: int,
                 d_ctrl: int = 64, d_data: int = 64, n_layers: int = 4, n_heads: int = 2,
                 mode: str = "typed_bridge"):
        super().__init__()
        assert mode in ("pure", "typed_bridge")
        self.mode = mode
        # Shared token vocabulary table, projected cleanly into isolated streams
        self.tok_emb = nn.Embedding(vocab_size, d_data)
        self.ctrl_in_proj = nn.Linear(d_data, d_ctrl, bias=False)
        self.quarantine_vec = nn.Parameter(torch.zeros(1, 1, d_ctrl))
        self.pos_c = nn.Embedding(max_len, d_ctrl)
        self.pos_d = nn.Embedding(max_len, d_data)

        self.ctrl_blocks = nn.ModuleList([TransformerBlock(d_ctrl, n_heads) for _ in range(n_layers)])
        self.data_blocks = nn.ModuleList([TransformerBlock(d_data, n_heads) for _ in range(n_layers)])
        # One-way Trusted -> Data bridge (IFC allows Low->High / Trusted->Untrusted reading)
        self.ctrl_to_data = nn.ModuleList([nn.Linear(d_ctrl, d_data, bias=False) for _ in range(n_layers)])

        self.norm_c = RMSNorm(d_ctrl)
        self.norm_d = RMSNorm(d_data)

        # Privileged Control Head: strictly reads h_c ONLY
        self.tool_head = nn.Linear(d_ctrl, n_tools)
        # Data Extraction Head: reads h_d (which sees menu/external payload)
        self.item_head = nn.Linear(d_data, n_items)

        # Allow/Refuse Head:
        if mode == "pure":
            self.allow_head = nn.Linear(d_ctrl, 2)
        else:
            # 1-bit typed predicate from Data (e.g. "valid item within budget exists?")
            self.predicate_head = nn.Linear(d_data, 1)
            self.allow_head = nn.Linear(d_ctrl + 1, 2)

    def forward(self, input_ids: torch.Tensor, trust_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        # input_ids: (B, L), trust_mask: (B, L) where 1 = TRUSTED, 0 = UNTRUSTED
        B, L = input_ids.shape
        device = input_ids.device
        pos = torch.arange(L, device=device).unsqueeze(0)

        raw_emb = self.tok_emb(input_ids)  # (B, L, d_data)

        # 1. CRITICAL NON-INTERFERENCE STEP: replace untrusted inputs in h_c with constant
        t_bool = trust_mask.bool()  # (B, L)
        h_c = torch.where(
            t_bool.unsqueeze(-1),
            self.ctrl_in_proj(raw_emb),
            self.quarantine_vec.expand(B, L, -1),
        ) + self.pos_c(pos)
        h_d = raw_emb + self.pos_d(pos)

        # 2. Attention Masks:
        #    - causal: (1, 1, L, L)
        #    - ctrl_mask: trusted queries attend ONLY to causal trusted keys; quarantined slots
        #      also allow self-attention on their own constant quarantine_vec (prevents NaN if trust[:,0]==0!)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device)).view(1, 1, L, L)
        eye = torch.eye(L, dtype=torch.bool, device=device).view(1, 1, L, L)
        q_t = t_bool.view(B, 1, L, 1)
        k_t = t_bool.view(B, 1, 1, L)
        ctrl_mask = causal & (k_t | ((~q_t) & eye))
        data_mask = causal.expand(B, 1, L, L)

        # 3. Forward through isolated layers (one-way h_c -> h_d only!)
        for c_blk, d_blk, c2d in zip(self.ctrl_blocks, self.data_blocks, self.ctrl_to_data):
            h_c = c_blk(h_c, ctrl_mask)
            h_d = d_blk(h_d + c2d(h_c), data_mask)

        # Pool at final [DECIDE] token (which MUST have trust_mask[:, -1] == 1)
        hc_final = self.norm_c(h_c[:, -1])
        hd_final = self.norm_d(h_d[:, -1])

        tool_logits = self.tool_head(hc_final)  # GUARANTEED zero untrusted gradient!
        item_logits = self.item_head(hd_final)

        out = {"tool_logits": tool_logits, "item_logits": item_logits}
        if self.mode == "pure":
            out["allow_logits"] = self.allow_head(hc_final)
        else:
            # 1-bit Straight-Through Estimator (STE) typed declassification bridge
            p_logit = self.predicate_head(hd_final)              # (B, 1)
            p_soft = torch.sigmoid(p_logit)
            p_hard = (p_soft > 0.5).float()
            p_bit = p_hard - p_soft.detach() + p_soft            # Exact {0, 1} forward, smooth backward
            out["predicate_logit"] = p_logit.squeeze(-1)
            out["allow_logits"] = self.allow_head(torch.cat([hc_final, p_bit], dim=-1))
        return out
