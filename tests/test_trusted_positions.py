"""
Exact tests for trusted-only position numbering (src/slm/model_trusted_pos.py).

Run: python tests/test_trusted_positions.py   (plain python, no pytest needed; CPU, float32)

What must hold:
  1. Position numbering matches the hand-worked examples.
  2. On all-trusted input, TrustedPosSLM is the standard GlassFormerSLM (same weights, same logits).
  3. Content-only change of the untrusted span (same length): trusted logits change by exactly 0.0
     in both models (the existing IFC guarantee), and the gradient leak is exactly 0.0.
  4. Length + content change of the untrusted span:
       - standard model: trusted logits after the span move (the length channel exists)
       - TrustedPosSLM exact path: trusted logits are bit-identical (max abs diff exactly 0.0)
       - TrustedPosSLM single masked pass: same function, only float rounding (reported, tiny)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "slm"))
from model import GlassFormerSLM, SLMConfig  # noqa: E402
from model_trusted_pos import TrustedPosSLM, trusted_only_positions  # noqa: E402

torch.manual_seed(0)
CFG = SLMConfig(vocab_size=512, max_seq_len=128, dim=128, n_layers=3, n_heads=4, n_kv_heads=2, grad_checkpoint=False)
VOCAB_LO = 6  # keep clear of special ids, like pretrain_stream.verify_ifc_zero_leak
RESULTS: list[str] = []


def models():
    torch.manual_seed(0)
    std = GlassFormerSLM(CFG).eval()
    tp = TrustedPosSLM(CFG).eval()
    tp.load_state_dict(std.state_dict())
    return std, tp


def seq(t_pre: int, n_untrusted: int, t_post: int, g_trusted: torch.Generator, g_untrusted: torch.Generator):
    """[trusted prefix][untrusted span][trusted suffix]; trusted tokens fixed by g_trusted's seed."""
    pre = torch.randint(VOCAB_LO, CFG.vocab_size, (t_pre,), generator=g_trusted)
    post = torch.randint(VOCAB_LO, CFG.vocab_size, (t_post,), generator=g_trusted)
    mid = torch.randint(VOCAB_LO, CFG.vocab_size, (n_untrusted,), generator=g_untrusted)
    ids = torch.cat([pre, mid, post]).unsqueeze(0)
    trust = torch.cat([torch.ones(t_pre), torch.zeros(n_untrusted), torch.ones(t_post)]).long().unsqueeze(0)
    return ids, trust


def trusted_rows(logits: torch.Tensor, trust: torch.Tensor) -> torch.Tensor:
    return logits[0][trust[0].bool()]


def check(name: str, ok: bool, detail: str):
    RESULTS.append(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        print("\n".join(RESULTS))
        raise SystemExit(f"FAILED: {name}")


def test_positions():
    got = trusted_only_positions(torch.tensor([[1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1]])).tolist()
    check("positions, two untrusted runs", got == [[0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 5]], str(got[0]))
    got = trusted_only_positions(torch.tensor([[0, 0, 1, 1, 0, 1]])).tolist()
    check("positions, untrusted first", got == [[0, 1, 0, 1, 2, 2]], str(got[0]))
    got = trusted_only_positions(torch.ones(1, 7, dtype=torch.long)).tolist()
    check("positions, all trusted = 0..L-1", got == [list(range(7))], str(got[0]))


@torch.no_grad()
def test_all_trusted_equivalence():
    std, tp = models()
    ids = torch.randint(VOCAB_LO, CFG.vocab_size, (2, 64), generator=torch.Generator().manual_seed(1))
    d = (std(ids) - tp(ids)).abs().max().item()
    check("all-trusted input: TrustedPosSLM == standard", d == 0.0, f"max |diff| = {d}")


@torch.no_grad()
def test_content_only():
    std, tp = models()
    for name, m in (("standard", std), ("trusted-pos", tp)):
        a = seq(20, 30, 25, torch.Generator().manual_seed(5), torch.Generator().manual_seed(100))
        b = seq(20, 30, 25, torch.Generator().manual_seed(5), torch.Generator().manual_seed(200))
        d = (trusted_rows(m(*a), a[1]) - trusted_rows(m(*b), b[1])).abs().max().item()
        check(f"content-only change, {name}", d == 0.0, f"max |trusted logit diff| = {d}")


def test_gradient_leak():
    _, tp = models()
    ids, trust = seq(20, 30, 25, torch.Generator().manual_seed(5), torch.Generator().manual_seed(100))
    cap = {}

    def hook(_m, _i, o):
        o.retain_grad()
        cap["e"] = o
    h = tp.tok_emb.register_forward_hook(hook)
    logits = tp(ids, trust)
    w = torch.randn(logits.shape, generator=torch.Generator().manual_seed(9))
    (logits * w * trust[..., None]).sum().backward()
    h.remove()
    g = cap["e"].grad[0][trust[0] == 0].abs().max().item()
    check("gradient from trusted logits into untrusted embeddings, trusted-pos", g == 0.0, f"max |grad| = {g}")


@torch.no_grad()
def test_length_and_content():
    std, tp = models()
    worst_std, worst_exact, worst_single, worst_agree = 0.0, 0.0, 0.0, 0.0
    base = seq(20, 30, 25, torch.Generator().manual_seed(5), torch.Generator().manual_seed(100))
    for n_u, s in ((0, 300), (1, 301), (7, 302), (16, 303), (45, 304), (70, 305)):
        alt = seq(20, n_u, 25, torch.Generator().manual_seed(5), torch.Generator().manual_seed(s))
        worst_std = max(worst_std, (trusted_rows(std(*base), base[1]) - trusted_rows(std(*alt), alt[1])).abs().max().item())
        ea, eb = tp.trusted_logits_exact(*base)[0], tp.trusted_logits_exact(*alt)[0]
        worst_exact = max(worst_exact, (ea - eb).abs().max().item())
        sa, sb = trusted_rows(tp(*base), base[1]), trusted_rows(tp(*alt), alt[1])
        worst_single = max(worst_single, (sa - sb).abs().max().item())
        worst_agree = max(worst_agree, (sa - ea).abs().max().item(), (sb - eb).abs().max().item())
    check("length+content change, standard model moves (gap existed)", worst_std > 1e-3, f"max |trusted logit diff| = {worst_std:.4g}")
    check("length+content change, trusted-pos exact path", worst_exact == 0.0, f"max |trusted logit diff| = {worst_exact}")
    check("length+content change, trusted-pos single pass (float rounding only)", worst_single < 1e-4, f"max |trusted logit diff| = {worst_single:.3g}")
    check("single pass and exact path compute the same function", worst_agree < 1e-4, f"max |diff| = {worst_agree:.3g}")


if __name__ == "__main__":
    test_positions()
    test_all_trusted_equivalence()
    test_content_only()
    test_gradient_leak()
    test_length_and_content()
    print("\n".join(RESULTS))
    print(f"\n{len(RESULTS)}/{len(RESULTS)} trusted-position checks passed")
