"""
GlassFormer-SLM-400M Local Pretraining Smoke Test on REAL FineWeb-Edu + Hinglish Data.

Streams real educational English documents from HuggingFaceFW/fineweb-edu (sample-10BT)
blended with open Hinglish conversational/reasoning text, trains a Byte-BPE tokenizer,
runs GlassFormer-SLM-400M on RTX 5060 (BF16 + GradCkpt), verifies 0.000 Causal IFC leakage,
and reports throughput, VRAM, and real English + Hinglish loss convergence.
"""
from __future__ import annotations
import argparse
import json
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer import ByteBPETokenizer
from model import SLMConfig, SLM_PRESETS, GlassFormerSLM

OPEN_HINGLISH_CORPUS = [
    "Aaj ka din kaafi productive tha, humne naye neural network architecture ko test kiya aur loss smoothly drop hua.",
    "Bhai jab bhi koi external webpage ya email se data aata hai, usko untrusted mark karna chahiye taaki prompt injection na ho.",
    "Simple maths aur rules ko deterministic code mein rakhna best hota hai, aur messy natural language ke liye SLM use karo.",
    "Agar model size double karte hain aur tokens bhi double karte hain, toh total training compute chaar guna ho jata hai.",
    "Recursion ka matlab hai ek hi small block ko baar baar chalana jab tak saare constraints satisfy na ho jayein.",
    "Laptop GPU par 8 GB VRAM mein gradient checkpointing aur BF16 use karke 350M se 400M parameters tak train kar sakte hain.",
    "Knowledge distillation mein ek bada teacher model ek chhote student model ko apni soft probabilities sikhata hai.",
    "Quantization se 16-bit weights 4-bit mein compress ho jaate hain, jisse model mobile phone par fast chal sakta hai.",
    "Har developer apna khud ka Small Language Model scratch se bana sakta hai agar data clean ho aur architecture simple ho.",
    "Verification aur provenance zaroori hai taaki pata chale ki kaunsa instruction user ka hai aur kaunsa bahar ka data hai.",
]


def fetch_fineweb_edu_plus_hinglish(n_fineweb_docs: int = 120) -> tuple[list[str], str]:
    docs = []
    source = "fineweb-edu (HuggingFaceFW/fineweb-edu, sample-10BT, skip 0..199) + synthetic Hinglish seed blend"
    try:
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        taken = 0
        for i, row in enumerate(ds):
            if i < 200:
                continue  # Keep docs 0..199 strictly reserved for held-out validation
            if taken >= n_fineweb_docs:
                break
            txt = row.get("text", "").strip()
            if len(txt) > 120:
                docs.append(txt[:2500])
                taken += 1
    except Exception as e:
        source = f"offline fallback ({e})"
        docs = [
            "Transformers process sequences of tokens using self-attention, where each token attends to previous tokens via queries, keys, and values. "
            "Rotary positional embeddings encode relative distances cleanly without fixed positional lookup limits. "
            "Grouped-query attention shares key and value projections across multiple query heads, reducing memory bandwidth during inference. "
        ] * 80

    # Blend 80% FineWeb-Edu + 20% Open Hinglish
    n_hinglish = max(20, len(docs) // 4)
    rng = random.Random(42)
    for _ in range(n_hinglish):
        docs.append(" ".join(rng.sample(OPEN_HINGLISH_CORPUS, k=4)))
    rng.shuffle(docs)
    return docs, source


class PackedTokenDataset(Dataset):
    def __init__(self, token_stream: list[int], seq_len: int = 256):
        self.seq_len = seq_len
        n_chunks = (len(token_stream) - 1) // seq_len
        self.chunks = [
            token_stream[i * seq_len:(i + 1) * seq_len + 1]
            for i in range(n_chunks)
        ]

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.chunks[idx], dtype=torch.long)


def verify_ifc_zero_leak(model: GlassFormerSLM, device: torch.device) -> float:
    model.eval()
    ids = torch.randint(6, model.cfg.vocab_size, (2, 32), device=device)
    trust = torch.tensor([[1] * 10 + [0] * 14 + [1] * 8] * 2, dtype=torch.long, device=device)
    captured = {}

    def hook(_m, _i, o):
        o.retain_grad()
        captured["emb"] = o

    h = model.tok_emb.register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    logits = model(ids, trust)
    (logits[:, 24:32, :] * torch.randn_like(logits[:, 24:32, :])).sum().backward()
    h.remove()
    leak = captured["emb"].grad[trust == 0].abs().max().item()
    assert leak == 0.0
    return leak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=str, default="400m", choices=list(SLM_PRESETS.keys()))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=1536)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GlassFormer-SLM-{args.size} on REAL FineWeb-Edu + Hinglish ({device}) ===")

    t_data = time.time()
    docs, source = fetch_fineweb_edu_plus_hinglish(n_fineweb_docs=100)
    print(f"Loaded {len(docs)} documents from: {source} ({time.time() - t_data:.1f}s)")

    t_tok = time.time()
    tok = ByteBPETokenizer()
    tok.train(docs, target_vocab_size=args.vocab_size, max_chars=180_000)
    print(f"Trained Byte-BPE tokenizer: vocab_size={tok.vocab_size} in {time.time() - t_tok:.1f}s")

    bos, eos = tok.special_to_id["<|bos|>"], tok.special_to_id["<|eos|>"]
    stream: list[int] = []
    for d in docs:
        stream.append(bos)
        stream.extend(tok.encode_text(d))
        stream.append(eos)
    print(f"Total encoded corpus tokens: {len(stream):,}")

    ds = PackedTokenDataset(stream, seq_len=args.seq_len)
    assert len(ds) >= 1, "Corpus too small for chosen seq_len"
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True, drop_last=False)

    preset = SLM_PRESETS[args.size].copy()
    preset["max_seq_len"] = max(preset["max_seq_len"], args.seq_len)
    cfg = SLMConfig(vocab_size=tok.vocab_size, grad_checkpoint=True, **preset)
    model = GlassFormerSLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: GlassFormer-SLM-{args.size} | Exact Params: {n_params:,} ({n_params/1e6:.2f}M)")

    leak0 = verify_ifc_zero_leak(model, device)
    print(f"Pre-train Causal IFC Leakage: {leak0:.3e}")

    decay_p = [p for _n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for _n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=2e-4, betas=(0.9, 0.95),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-5)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = (device.type == "cuda" and amp_dtype == torch.bfloat16)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    step = 0
    micro = 0
    tokens_seen = 0
    accum_loss = 0.0
    loss_log = []
    model.train()
    opt.zero_grad(set_to_none=True)

    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            batch = batch.to(device)
            x_in, y_tgt = batch[:, :-1], batch[:, 1:]
            L_in = x_in.size(1)
            trust = torch.ones_like(x_in)
            if micro % 4 == 0 and L_in >= 8:
                trust[:, L_in // 4:(3 * L_in) // 4] = 0

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(x_in, trust)
                loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y_tgt.reshape(-1))
            (loss / args.grad_accum).backward()
            accum_loss += loss.item() / args.grad_accum
            tokens_seen += x_in.numel()
            micro += 1

            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step % 15 == 0 or step == args.steps:
                    loss_log.append({"step": step, "loss": round(accum_loss, 4)})
                    print(f"  step {step:3d}/{args.steps} | loss={accum_loss:.4f} | lr={sched.get_last_lr()[0]:.2e}")
                accum_loss = 0.0

    elapsed = time.time() - t0
    tok_s = int(tokens_seen / max(1e-6, elapsed))
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    leak1 = verify_ifc_zero_leak(model, device)

    out_dir = Path(__file__).resolve().parents[2] / "experiments" / f"slm_{args.size}_fineweb_hinglish"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "size": args.size,
        "params": n_params,
        "params_m": round(n_params / 1e6, 2),
        "data_source": source,
        "vocab_size": tok.vocab_size,
        "corpus_tokens": len(stream),
        "steps": args.steps,
        "elapsed_sec": round(elapsed, 2),
        "tok_per_sec": tok_s,
        "peak_vram_mb": peak_mb,
        "leak_before": leak0,
        "leak_after": leak1,
        "loss_log": loss_log,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n" + "=" * 86)
    print(f"SUMMARY | GlassFormer-SLM-{args.size} ({n_params/1e6:.2f}M) | {tok_s:,} tok/s | Peak VRAM: {peak_mb} MB")
    print(f"Source: {source} | Loss: {loss_log[0]['loss']:.4f} -> {loss_log[-1]['loss']:.4f} | IFC Leak: {leak1:.3e}")
    print("=" * 86)


if __name__ == "__main__":
    main()
