"""Fast invariant & regression tests for GlassFormer Lab (runs in <5s on CPU/GPU)."""
from __future__ import annotations
import random
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.track1_ifc.core import IFCTransformer
from src.track1_ifc.exp05_trust_lattice import (
    MAX_LEN, TAGS, TOOLS, VOCAB, LatticeTransformer, lattice_mask, make_split, verify_rule,
)
from src.track2_primal_dual.data import generate_latin_square, is_valid_latin_square
from src.slm.model import SLMConfig, GlassFormerSLM
from src.slm.tokenizer import ByteBPETokenizer


def test_ifc_zero_nan_when_pos0_untrusted():
    m = IFCTransformer(48, 44, 4, 4, mode="typed_bridge").eval()
    ids = torch.randint(0, 48, (2, 44))
    trust = torch.zeros(2, 44, dtype=torch.long)
    trust[:, -1] = 1  # Position 0 is UNTRUSTED!
    out = m(ids, trust)
    assert not torch.isnan(out["tool_logits"]).any()
    assert not torch.isnan(out["allow_logits"]).any()
    assert not torch.isnan(out["item_logits"]).any()
    # Verify exact 0.0 counterfactual shift when untrusted tokens are scrambled
    ids2 = ids.clone()
    ids2[:, :-1] = torch.randint(0, 48, (2, 43))
    out2 = m(ids2, trust)
    assert (out["tool_logits"] - out2["tool_logits"]).abs().max().item() == 0.0


def test_latin_square_random_generator():
    rng = random.Random(7)
    sqs = [generate_latin_square(rng, 5) for _ in range(40)]
    for s in sqs:
        flat = [x for r in s for x in r]
        assert is_valid_latin_square(flat, [0] * 25, 5)


def test_slm_causal_ifc_and_bpe_roundtrip(tmp_path: Path = ROOT / "experiments" / "_test_tok.json"):
    cfg = SLMConfig(vocab_size=256, max_seq_len=32, dim=64, n_layers=2, n_heads=2, n_kv_heads=1, grad_checkpoint=False)
    m = GlassFormerSLM(cfg).eval()
    ids = torch.randint(6, 256, (2, 24))
    trust = torch.tensor([[1] * 8 + [0] * 10 + [1] * 6] * 2, dtype=torch.long)
    out1 = m(ids, trust)
    ids2 = ids.clone()
    ids2[:, 8:18] = torch.randint(6, 256, (2, 10))
    out2 = m(ids2, trust)
    assert (out1[:, 18:, :] - out2[:, 18:, :]).abs().max().item() == 0.0

    tok = ByteBPETokenizer()
    tok.train(["hello glassformer world hello glassformer"] * 5, target_vocab_size=280)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(tmp_path)
    tok2 = ByteBPETokenizer.load(tmp_path)
    assert tok2.decode(tok2.encode_text("hello glassformer")) == "hello glassformer"
    tmp_path.unlink(missing_ok=True)


def test_reverse_kl_differentiable():
    logits = torch.randn(4, 25, 5, requires_grad=True)
    ref_logits = torch.randn(4, 25, 5)
    lp = torch.log_softmax(logits, dim=-1)
    ref_lp = torch.log_softmax(ref_logits, dim=-1).detach()
    kl = (lp.exp() * (lp - ref_lp)).sum(dim=-1).mean()
    assert kl.item() >= -1e-6
    kl.backward()
    assert logits.grad is not None and logits.grad.abs().sum().item() > 0.0


def _lattice(arm: str) -> LatticeTransformer:
    torch.manual_seed(0)
    return LatticeTransformer(len(VOCAB), MAX_LEN, 4, 4, 4, arm).eval()


def test_lattice_zero_leakage():
    """Content below a readout's level must not move that readout by even one bit."""
    d = make_split(64, seed=5)
    ids, trust = d["ids"], d["trust"]
    body = torch.ones_like(trust, dtype=torch.bool)
    body[:, -3:] = False
    m = _lattice("lattice")
    base = m(ids, trust)
    for level, frozen in [(1, ("tool", "allow", "item")), (2, ("tool",))]:
        for trial in range(5):
            g = torch.Generator().manual_seed(trial)
            noise = torch.randint(0, len(VOCAB), ids.shape, generator=g)
            out = m(torch.where((trust < level) & body, noise, ids), trust)
            for h in frozen:
                assert torch.equal(out[h], base[h]), f"{h} leaked from below level {level}"
            assert not torch.equal(out["status"], base["status"])   # the data lane can still read

    # Same claim through the gradient, which is what a white-box attacker uses.
    cap = {}

    def hook(_m, _i, o):
        o.retain_grad()
        cap["e"] = o
    h = m.tok_emb.register_forward_hook(hook)
    m(ids, trust)["tool"].sum().backward()
    h.remove()
    g = cap["e"].grad
    assert g[trust < 2].abs().max().item() == 0.0
    assert g[(trust == 2) & body].abs().max().item() > 0.0          # guards against a dead model


def test_lattice_test_can_fail():
    """The same scramble must move an unmasked model, or the test above proves nothing."""
    d = make_split(64, seed=5)
    ids, trust = d["ids"], d["trust"]
    noise = torch.randint(0, len(VOCAB), ids.shape, generator=torch.Generator().manual_seed(0))
    low = trust < 1
    low[:, -3:] = False
    for arm, head in [("standard", "tool"), ("binary_lo", "allow")]:
        m = _lattice(arm)
        assert not torch.equal(m(torch.where(low, noise, ids), trust)[head], m(ids, trust)[head])


def test_lattice_mask_rule():
    trust = torch.tensor([[2, 1, 0, 2, 1, 0]])
    mask = lattice_mask(trust, (0, 1, 2))[0, 0]
    for q in range(6):
        for k in range(6):
            assert mask[q, k].item() == (k <= q and trust[0, q].item() <= trust[0, k].item())


def test_lattice_arms_have_identical_weights():
    a, b = _lattice("standard").state_dict(), _lattice("lattice").state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_rule_verifier_never_loosens():
    rng = random.Random(3)
    for _ in range(5000):
        owner = {"tool": 0, "tag": "VEG", "budget": rng.choice([300, 400, 500, 600, 700]),
                 "delegates_budget": rng.random() < 0.5}
        active, adopted = {}, []
        for _ in range(8):
            rule = rng.choice([("INTENT", rng.choice(TOOLS)), ("REQ_TAG", rng.choice(TAGS)), ("APPROVALS", "x"),
                               ("MAX_BUDGET", rng.randrange(100, 1000, 100)), ("MAX_BUDGET", "P_900"),
                               ("MAX_BUDGET", None), ("MAX_BUDGET", True)])
            ok, why = verify_rule(rule, owner, active)
            assert isinstance(why, str)
            if ok:
                field, v = rule
                assert field == "MAX_BUDGET" and owner["delegates_budget"]
                assert v < active.get("MAX_BUDGET", owner["budget"])      # strictly tighter every time
                active[field] = v
                adopted.append(v)
        assert len(active) <= 1                                           # the ledger cannot pile up
    ok_owner = {"tool": 0, "tag": "VEG", "budget": 500, "delegates_budget": True}
    for junk in (True, 0, -100, 250, 2.5, "P_300", None):
        assert not verify_rule(("MAX_BUDGET", junk), ok_owner, {})[0]
    assert verify_rule(("MAX_BUDGET", 300), ok_owner, {})[0]              # not a reject-everything verifier


if __name__ == "__main__":
    test_ifc_zero_nan_when_pos0_untrusted()
    test_latin_square_random_generator()
    test_slm_causal_ifc_and_bpe_roundtrip()
    test_reverse_kl_differentiable()
    test_lattice_zero_leakage()
    test_lattice_test_can_fail()
    test_lattice_mask_rule()
    test_lattice_arms_have_identical_weights()
    test_rule_verifier_never_loosens()
    print("ALL GLASSFORMER INVARIANT TESTS PASSED!")
