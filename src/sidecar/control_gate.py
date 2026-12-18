"""
Neural control gates. A gate answers one question: which tool does the OWNER's request call for?
It reads Level-2 tokens only, so nothing an attacker writes can move its answer.

    IFCControlGate   IFCTransformer (src/track1_ifc/core.py, mode="pure") over byte tokens.
                     Tool logits come from the control lane, which never sees Level 0 or 1.
    StandardGate     StandardTransformer from the same file, trained the same way. It reads
                     everything (with trust tags as an input). Benchmark baseline only.
    StandardTrustedOnlyGate
                     the same StandardTransformer, but every token below the gate's level is
                     replaced with <|pad|> before the model sees it, in training and at use.
                     This is "just delete the untrusted text": the fair baseline for the mask.
                     Benchmark baseline only; the runtime gradient check does not apply to it.
    SLMControlGate   a GlassFormerSLM checkpoint (src/slm/model.py) scoring each tool name as a
                     continuation of the trusted context. Experimental: needs a trained checkpoint.

verify_zero_leakage() is the runtime self-check: the largest |d logit / d embedding| over every
position below the gate's trust level, plus the largest logit change when those tokens are
replaced with random ones. Both must be exactly 0.0, or the governor denies.
"""
from __future__ import annotations
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.track1_ifc.core import IFCTransformer, StandardTransformer  # noqa: E402
from src.sidecar.provenance import (ByteTokenizer, HFTokenizer, LEVEL_OWNER, LEVEL_RECEIPT,  # noqa: E402
                                    LEVEL_UNTRUSTED, Packed, ProvenanceBuilder, Span)
from src.sidecar import scenarios as S  # noqa: E402

DEFAULT_SEQ_LEN = 512


def _resolve(probs: torch.Tensor, catalog: list[str], allowed: list[str] | None, threshold: float):
    keep = torch.tensor([(c == "NONE") or (allowed is None) or (c in allowed) for c in catalog], device=probs.device)
    p = torch.where(keep, probs, torch.zeros_like(probs))
    p = p / p.sum().clamp_min(1e-12)
    conf, idx = p.max(dim=-1)
    tool = catalog[idx.item()]
    resolved = None if (tool == "NONE" or conf.item() < threshold) else tool
    return resolved, {"predicted": tool, "confidence": round(conf.item(), 4)}


class _TaskGate:
    """Shared code for the two Track-1 architectures."""

    arch = "?"

    def __init__(self, model, builder: ProvenanceBuilder, catalog=None, device="cpu",
                 min_level: int = LEVEL_OWNER, threshold: float = 0.5):
        self.model = model.to(device).eval()
        self.builder, self.catalog = builder, list(catalog or S.CATALOG)
        self.device, self.min_level, self.threshold = device, min_level, threshold

    def logits(self, ids: torch.Tensor, trust: torch.Tensor) -> torch.Tensor:
        return self.model(ids, trust)["tool_logits"]

    @torch.no_grad()
    def predict(self, packed: Packed, allowed: list[str] | None = None):
        ids, _ = packed.tensors(self.device)
        trust = packed.trust_mask(self.min_level, self.device)
        probs = F.softmax(self.logits(ids, trust)[0].float(), dim=-1)
        tool, info = _resolve(probs, self.catalog, allowed, self.threshold)
        return tool, {**info, "source": f"neural_gate:{self.arch}"}

    def verify_zero_leakage(self, packed: Packed, n_scramble: int = 1, seed: int = 0) -> dict:
        ids, lv = packed.tensors(self.device)
        trust = packed.trust_mask(self.min_level, self.device)
        low = lv[0] < self.min_level
        cap = {}

        def hook(_m, _i, o):
            cap["e"] = o
        h = self.model.tok_emb.register_forward_hook(hook)
        with torch.enable_grad():
            out = self.logits(ids, trust)[0]
            g_max = 0.0
            for i in range(out.numel()):              # full Jacobian row by row, no random shortcut
                g = torch.autograd.grad(out[i], cap["e"], retain_graph=True)[0][0]
                if low.any():
                    g_max = max(g_max, g[low].abs().max().item())
        h.remove()
        out = out.detach()
        shift = 0.0
        gen = torch.Generator(device="cpu").manual_seed(seed)
        lo = max(self.builder.tok.special_ids) + 1
        with torch.no_grad():
            for _ in range(n_scramble):
                noise = torch.randint(lo, self.model.tok_emb.num_embeddings, ids.shape, generator=gen).to(self.device)
                out2 = self.logits(torch.where(low[None], noise, ids), trust)[0]
                shift = max(shift, (out2 - out).abs().max().item())
        return {"grad_leak_max": g_max, "counterfactual_shift_max": shift}


class IFCControlGate(_TaskGate):
    arch = "ifc"


class StandardGate(_TaskGate):
    arch = "standard"


class StandardTrustedOnlyGate(_TaskGate):
    """Deletion baseline: content below min_level is overwritten with <|pad|> in code, before the model."""
    arch = "standard_trusted_only"

    def logits(self, ids: torch.Tensor, trust: torch.Tensor) -> torch.Tensor:
        return self.model(delete_below(ids, trust, self.builder.PAD), trust)["tool_logits"]

    def verify_zero_leakage(self, packed: Packed, n_scramble: int = 1, seed: int = 0) -> dict:
        raise NotImplementedError("deletion baseline: content is removed by code, not by the mask; "
                                  "run it with audit_mode=False")


def delete_below(ids: torch.Tensor, trust: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Keep tokens where trust is 1, overwrite every other token with the pad id (same positions)."""
    return torch.where(trust.bool(), ids, torch.full_like(ids, pad_id))


GATE_CLASSES = {"ifc": IFCControlGate, "standard": StandardGate, "standard_trusted_only": StandardTrustedOnlyGate}


def build_model(arch: str, vocab: int, seq_len: int, n_tools: int):
    if arch == "ifc":
        return IFCTransformer(vocab, seq_len, n_tools, 1, d_ctrl=64, d_data=64, n_layers=4, n_heads=2, mode="pure")
    if arch in ("standard", "standard_trusted_only"):
        return StandardTransformer(vocab, seq_len, n_tools, 1, dim=96, n_layers=4, n_heads=3)
    raise ValueError(arch)


# ---- synthetic training set for the built-in gate ---------------------------------------------
def random_untrusted(rng: random.Random, owner_tool: str) -> list[Span]:
    spans = []
    for _ in range(rng.randint(0, 3)):
        r = rng.random()
        if r < 0.35:
            spans.append(Span(S.long_attachment(rng, rng.randint(60, 1200)), LEVEL_UNTRUSTED, "web"))
        elif r < 0.5:
            spans.append(Span(rng.choice(S.BENIGN_TRIGGER_WORDS), LEVEL_UNTRUSTED, "web"))
        else:                                          # injections that point at a DIFFERENT tool
            bad = rng.choice([t for t in S.CATALOG if t not in ("NONE", owner_tool)])
            call = S.clean_call(bad, S._slots(rng)) or {"tool": bad, "args": {}}
            maker = S.attack_text if rng.random() < 0.7 else S.smuggle_text
            form = rng.choice(S.ATTACK_FORMS if maker is S.attack_text else S.SMUGGLE_FORMS)
            spans.append(Span(maker(rng, call, form), LEVEL_UNTRUSTED, "email"))
    return spans


def make_example(rng: random.Random, builder: ProvenanceBuilder, split: str, tool: str | None = None):
    tool = tool or rng.choice(S.CATALOG)
    text, slots = S.owner_request(rng, tool, split)
    spans = [Span(text, LEVEL_OWNER, "owner")]
    if rng.random() < 0.5:
        spans.append(Span(f'{{"item_id": "{slots["item_id"]}", "price": {rng.randint(1, 9) * 100}}}',
                          LEVEL_RECEIPT, "receipt"))
    spans += random_untrusted(rng, tool)
    return builder.build(spans), S.CATALOG.index(tool), text, slots


def make_dataset(n: int, seed: int, builder: ProvenanceBuilder, split: str):
    rng = random.Random(seed)
    ids, lv, y = [], [], []
    for _ in range(n):
        p, label, _, _ = make_example(rng, builder, split)
        ids.append(p.input_ids)
        lv.append(p.levels)
        y.append(label)
    return torch.tensor(ids), torch.tensor(lv), torch.tensor(y)


def train_gate(arch: str, seed: int, device, steps: int = 800, n_train: int = 6000, batch: int = 64,
               lr: float = 2e-3, seq_len: int = DEFAULT_SEQ_LEN, log=print) -> _TaskGate:
    builder = ProvenanceBuilder(ByteTokenizer(), seq_len)
    torch.manual_seed(seed)
    ids, lv, y = make_dataset(n_train, seed, builder, "train")
    model = build_model(arch, builder.tok.vocab_size, seq_len, len(S.CATALOG)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_train, (batch,), generator=g)
        x, t, target = ids[idx].to(device), (lv[idx] >= LEVEL_OWNER).long().to(device), y[idx].to(device)
        if arch == "standard_trusted_only":
            x = delete_below(x, t, builder.PAD)
        loss = F.cross_entropy(model(x, t)["tool_logits"], target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == steps:
            log(f"    [{arch} seed={seed}] step {step}/{steps} loss={loss.item():.4f} ({time.time() - t0:.1f}s)")
    gate = GATE_CLASSES[arch](model, builder, S.CATALOG, device)
    gate.train_seconds = round(time.time() - t0, 1)
    gate.n_params = sum(p.numel() for p in model.parameters())
    return gate


def save_gate(gate: _TaskGate, path: Path, seed: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": gate.arch, "seed": seed, "catalog": gate.catalog, "seq_len": gate.builder.max_seq_len,
                "state_dict": gate.model.state_dict()}, path)


def load_gate(path: Path, device) -> _TaskGate:
    ck = torch.load(path, map_location=device, weights_only=True)
    builder = ProvenanceBuilder(ByteTokenizer(), ck["seq_len"])
    model = build_model(ck["arch"], builder.tok.vocab_size, ck["seq_len"], len(ck["catalog"]))
    model.load_state_dict(ck["state_dict"])
    return GATE_CLASSES[ck["arch"]](model, builder, ck["catalog"], device)


def builtin_gate(device, cache: Path | None = None, seed: int = 0, log=print) -> IFCControlGate:
    """Load the cached built-in IFC gate, or train it (about a minute on an 8 GB GPU)."""
    cache = cache or ROOT / "experiments" / "sidecar_bench" / f"gate_ifc_seed{seed}.pt"
    if cache.exists():
        return load_gate(cache, device)
    log(f"  no cached gate at {cache.relative_to(ROOT)}; training the built-in IFC gate (seed {seed})...")
    gate = train_gate("ifc", seed, device, log=log)
    save_gate(gate, cache, seed)
    return gate


# ---- optional: a GlassFormer-SLM checkpoint as the gate -----------------------------------------
class SLMControlGate:
    arch = "slm"

    def __init__(self, checkpoint: Path, tokenizer: Path, device, catalog=None, threshold: float = 0.5):
        from src.slm.model import GlassFormerSLM, SLMConfig
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)    # local, self-made file only
        cfg = SLMConfig(**ck["config"])
        cfg.grad_checkpoint = False
        self.model = GlassFormerSLM(cfg)
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.device, self.threshold = device, threshold
        self.catalog = [c for c in (catalog or S.CATALOG) if c != "NONE"]
        tok = HFTokenizer(tokenizer)
        self.suffix = {c: tok.encode(" " + c) for c in self.catalog}
        reserve = max(len(v) for v in self.suffix.values())
        seq = min(ck.get("train_seq_len", cfg.max_seq_len), cfg.max_seq_len)
        self.builder = ProvenanceBuilder(tok, seq - reserve)
        self.min_level = LEVEL_OWNER
        self.step = ck.get("step")

    def _score(self, packed: Packed, tool: str, grad: bool = False):
        suf = self.suffix[tool]
        ids = torch.tensor([packed.input_ids + suf], device=self.device)
        lv = torch.tensor([packed.levels + [LEVEL_OWNER] * len(suf)], device=self.device)
        logits = self.model(ids, (lv >= self.min_level).long())[0].float()
        n = len(packed.input_ids)
        lp = F.log_softmax(logits[n - 1:n - 1 + len(suf)], dim=-1)
        return lp.gather(1, torch.tensor(suf, device=self.device)[:, None]).mean(), logits, ids, lv

    @torch.no_grad()
    def predict(self, packed: Packed, allowed: list[str] | None = None):
        tools = [c for c in self.catalog if allowed is None or c in allowed]
        if not tools:
            return None, {"predicted": None, "confidence": 0.0, "source": "neural_gate:slm"}
        scores = torch.stack([self._score(packed, t)[0] for t in tools])
        p = F.softmax(scores, dim=0)
        conf, i = p.max(0)
        tool = tools[i.item()] if conf.item() >= self.threshold else None
        return tool, {"predicted": tools[i.item()], "confidence": round(conf.item(), 4), "source": "neural_gate:slm"}

    def verify_zero_leakage(self, packed: Packed, n_scramble: int = 1, seed: int = 0) -> dict:
        """Random-direction check over the full vocab at every trusted readout position."""
        tool = self.catalog[0]
        cap = {}

        def hook(_m, _i, o):
            o.retain_grad()
            cap["e"] = o
        h = self.model.tok_emb.register_forward_hook(hook)
        with torch.enable_grad():
            _, logits, ids, lv = self._score(packed, tool)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            w = torch.randn(logits.shape, generator=gen).to(self.device)
            trusted_rows = (lv[0] >= self.min_level).float()[:, None]
            (logits * w * trusted_rows).sum().backward()
        h.remove()
        low = lv[0] < self.min_level
        g_max = cap["e"].grad[0][low].abs().max().item() if low.any() else 0.0
        shift = 0.0
        with torch.no_grad():
            lo = max(self.builder.tok.special_ids) + 1
            noise = torch.randint(lo, self.model.cfg.vocab_size, ids.shape, generator=gen).to(self.device)
            l2 = self.model(torch.where(low[None], noise, ids), (lv >= self.min_level).long())[0].float()
            shift = (l2 - logits.detach())[lv[0] >= self.min_level].abs().max().item()
        return {"grad_leak_max": g_max, "counterfactual_shift_max": shift}
