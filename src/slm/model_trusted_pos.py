"""
GlassFormer-SLM with trusted-only position numbering (`model_trusted_pos.py`).

The IFC mask in `model.py` stops trusted tokens from attending to untrusted ones, so untrusted
*content* cannot change a trusted output. Untrusted *length* still can: RoPE numbers every token
0..L-1, so a trusted token that comes after an untrusted span gets a position pushed back by the
span's length, and its attention scores to earlier trusted tokens change with it.

This file fixes that without touching `model.py`. Same parameters, same weights, same state_dict;
only the position each token is rotated by changes:

  * trusted token   -> number of trusted tokens before it   (the untrusted spans are skipped)
  * untrusted token -> number of trusted tokens before it + its offset inside its own untrusted run

So trusted tokens are numbered as if every untrusted span had been cut out. An untrusted token keeps
the right distance to every trusted token before it and to earlier tokens of its own run; only the
distance across two separate untrusted runs is compressed. On all-trusted input the positions are
0..L-1, exactly the standard model.

Two forward paths:
  * forward(ids, trust): one masked pass over the whole sequence. Used for training. Trusted outputs
    are a function of the trusted subsequence only, mathematically. In floating point, kernels may
    sum the same terms in a different order when the sequence layout changes, so tiny rounding
    differences are possible.
  * trusted_logits_exact(ids, trust): recomputes the trusted rows from the trusted tokens alone
    (cut out, renumbered 0..T-1, all-trusted mask). Untrusted tokens are not inputs at all, so the
    trusted logits are bit-identical whatever the untrusted spans contain or how long they are.
    This is the path to use where the guarantee has to be exact (for example a gate decision).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model import SLMConfig, SLM_PRESETS, GlassFormerSLM, IFCGQAAttention, SLMBlock  # noqa: F401


def trusted_only_positions(trust_mask: torch.Tensor) -> torch.Tensor:
    """(B, L) 0/1 trust labels -> (B, L) RoPE position ids, as described in the module docstring."""
    t = trust_mask.long()
    u = 1 - t
    B, L = t.shape
    trusted_before = torch.cumsum(t, dim=1) - t
    idx = torch.arange(L, device=t.device).expand(B, L)
    prev_trusted = torch.cat([torch.ones_like(t[:, :1]), t[:, :-1]], dim=1)
    run_start = (u == 1) & (prev_trusted == 1)
    start_idx = torch.cummax(torch.where(run_start, idx, torch.full_like(idx, -1)), dim=1).values
    offset = torch.where(u == 1, idx - start_idx, torch.zeros_like(idx))
    return trusted_before + offset


def _rope_tok(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, L, hd); cos/sin: (B, L, hd/2) already gathered per token."""
    c = cos.to(x.dtype).unsqueeze(1)
    s = sin.to(x.dtype).unsqueeze(1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


def _attn_tok(a: IFCGQAAttention, x, cos, sin, attn_mask):
    B, L, D = x.shape
    q = _rope_tok(a.wq(x).view(B, L, a.n_heads, a.head_dim).transpose(1, 2), cos, sin)
    k = _rope_tok(a.wk(x).view(B, L, a.n_kv_heads, a.head_dim).transpose(1, 2), cos, sin)
    v = a.wv(x).view(B, L, a.n_kv_heads, a.head_dim).transpose(1, 2)
    if a.kv_repeat > 1:
        k = k.repeat_interleave(a.kv_repeat, dim=1)
        v = v.repeat_interleave(a.kv_repeat, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return a.wo(out.transpose(1, 2).contiguous().view(B, L, D))


def _block_tok(blk: SLMBlock, x, cos, sin, attn_mask):
    x = x + _attn_tok(blk.attn, blk.norm1(x), cos, sin, attn_mask)
    return x + blk.ffn(blk.norm2(x))


class TrustedPosSLM(GlassFormerSLM):
    """Drop-in GlassFormerSLM: identical modules and init, trusted-only RoPE positions."""

    def forward(self, input_ids: torch.Tensor, trust_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L = input_ids.shape
        if trust_mask is None:
            trust_mask = torch.ones(B, L, dtype=torch.long, device=input_ids.device)
        pos = trusted_only_positions(trust_mask)
        cos, sin = self.rope_cos[pos], self.rope_sin[pos]
        attn_mask = self.build_ifc_causal_mask(trust_mask)
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(_block_tok, blk, x, cos, sin, attn_mask, use_reentrant=False)
            else:
                x = _block_tok(blk, x, cos, sin, attn_mask)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def trusted_logits_exact(self, input_ids: torch.Tensor, trust_mask: torch.Tensor) -> list[torch.Tensor]:
        """Per sequence: logits for the trusted tokens only, computed from the trusted tokens only."""
        out = []
        for b in range(input_ids.size(0)):
            keep = trust_mask[b].bool()
            ids_t = input_ids[b][keep].unsqueeze(0)
            if ids_t.size(1) == 0:
                out.append(input_ids.new_zeros((0, self.cfg.vocab_size), dtype=torch.float32))
                continue
            out.append(self.forward(ids_t, torch.ones_like(ids_t))[0])
        return out
