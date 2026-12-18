"""
GlassFormer-SLM: Domain-Agnostic From-Scratch Causal SLM with Native-IFC Masking.
RoPE + FP32-safe RMSNorm + SwiGLU + GQA + 0-Extra-Param Causal Non-Interference Attention.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class SLMConfig:
    vocab_size: int = 2048
    max_seq_len: int = 256
    dim: int = 1280
    n_layers: int = 22
    n_heads: int = 20
    n_kv_heads: int = 4
    ffn_mult: float = 2.667
    rope_theta: float = 10000.0
    grad_checkpoint: bool = True


SLM_PRESETS: dict[str, dict] = {
    "10m":  dict(dim=384,  n_layers=6,  n_heads=6,  n_kv_heads=2, max_seq_len=256),
    "35m":  dict(dim=512,  n_layers=10, n_heads=8,  n_kv_heads=4, max_seq_len=512),
    "100m": dict(dim=768,  n_layers=12, n_heads=12, n_kv_heads=4, max_seq_len=1024),
    "250m": dict(dim=1024, n_layers=20, n_heads=16, n_kv_heads=4, max_seq_len=1024),
    "400m": dict(dim=1280, n_layers=22, n_heads=20, n_kv_heads=4, max_seq_len=2048),
    "1b":   dict(dim=2048, n_layers=24, n_heads=32, n_kv_heads=8, max_seq_len=2048),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        out = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return out.to(x.dtype) * self.weight


def precompute_rope(head_dim: int, max_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    L = x.size(2)
    assert L <= cos.size(0), f"Sequence length {L} exceeds max_seq_len {cos.size(0)}"
    c = cos[:L].to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin[:L].to(x.dtype).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class IFCGQAAttention(nn.Module):
    def __init__(self, cfg: SLMConfig):
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0, "dim must be divisible by n_heads"
        assert cfg.n_heads % cfg.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.head_dim = cfg.dim // cfg.n_heads
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.kv_repeat = cfg.n_heads // cfg.n_kv_heads
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q = apply_rope(self.wq(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.wk(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.wv(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.wo(out.transpose(1, 2).contiguous().view(B, L, D))


class SwiGLUFFN(nn.Module):
    def __init__(self, cfg: SLMConfig):
        super().__init__()
        hidden = ((int(cfg.dim * cfg.ffn_mult) + 63) // 64) * 64
        self.w1 = nn.Linear(cfg.dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.dim, bias=False)
        self.w3 = nn.Linear(cfg.dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class SLMBlock(nn.Module):
    def __init__(self, cfg: SLMConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = IFCGQAAttention(cfg)
        self.norm2 = RMSNorm(cfg.dim)
        self.ffn = SwiGLUFFN(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class GlassFormerSLM(nn.Module):
    def __init__(self, cfg: SLMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList([SLMBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = resid_std if (name.endswith(".wo") or name.endswith(".w2")) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    @staticmethod
    def build_ifc_causal_mask(trust_mask: torch.Tensor) -> torch.Tensor:
        B, L = trust_mask.shape
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=trust_mask.device)).view(1, 1, L, L)
        q_t = trust_mask.bool().view(B, 1, L, 1)
        k_t = trust_mask.bool().view(B, 1, 1, L)
        return causal & ((~q_t) | k_t)

    def forward(self, input_ids: torch.Tensor, trust_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L = input_ids.shape
        x = self.tok_emb(input_ids)
        if trust_mask is None:
            trust_mask = torch.ones(B, L, dtype=torch.long, device=input_ids.device)
        attn_mask = self.build_ifc_causal_mask(trust_mask)
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(blk, x, self.rope_cos, self.rope_sin, attn_mask, use_reentrant=False)
            else:
                x = blk(x, self.rope_cos, self.rope_sin, attn_mask)
        return self.lm_head(self.norm(x))
