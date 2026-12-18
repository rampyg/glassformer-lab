"""
Matched comparison: standard GlassFormer-SLM vs trusted-only position numbering (`exp_trusted_positions.py`).

Both arms use the same preset, tokenizer, streamed FineWeb-Edu data, mixed-trust scheme (the one in
pretrain_stream.stream_train_batches: per batch, p=0.25, one contiguous untrusted span), token budget,
optimizer, schedule and seeds. With the same seed both arms start from identical weights and see
identical batches; only the RoPE positions differ.

  python src/slm/exp_trusted_positions.py --arm standard --seed 0      # one run -> runs/standard_s0.json
  python src/slm/exp_trusted_positions.py --arm trusted_pos --seed 0
  python src/slm/exp_trusted_positions.py --summarize                   # -> experiments/slm_trusted_positions/metrics.json
  python src/slm/exp_trusted_positions.py --all                         # every arm x seed, then summarize

Metrics per run (after training):
  val_loss / val_ppl      FineWeb-Edu held-out chunks, all trusted (pretrain_stream.evaluate_val_ppl)
  relabel_trusted_loss    held-out chunks with a middle span labelled untrusted; loss on trusted positions
  insert_loss[m]          trusted prefix P (128 tok) + foreign untrusted span of m tokens + trusted
                          continuation C (128 tok) of the same document; loss on C. m=0 is the plain text.
  grad_leak               max |d trusted logits / d untrusted embeddings| (must be 0.0)
  content_shift           max |trusted logit change| when the untrusted span's content is replaced (must be 0.0)
  length_shift            max |trusted logit change| when the untrusted span goes from 64 to 256 tokens
                          (new content too). For trusted_pos also via the exact trusted-only path.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import SLMConfig, SLM_PRESETS, GlassFormerSLM  # noqa: E402
from model_trusted_pos import TrustedPosSLM  # noqa: E402
from pretrain_stream import (build_val_chunks, evaluate_val_ppl, get_amp_dtype, get_lr,  # noqa: E402
                             stream_train_batches, verify_ifc_zero_leak)

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "experiments" / "slm_trusted_positions"
ARMS = {"standard": GlassFormerSLM, "trusted_pos": TrustedPosSLM}
INSERT_M = [0, 16, 64, 256]
P_LEN, C_LEN = 128, 128


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return p.name


@torch.no_grad()
def masked_loss(model, ids, trust, tgt, keep, amp_dtype, device):
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        logits = model(ids, trust)
    ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view_as(tgt)
    return (ce * keep).sum().item(), keep.sum().item()


@torch.no_grad()
def relabel_loss(model, val_chunks, device, amp_dtype, seq_len):
    rng = random.Random(1234)
    tot, n = 0.0, 0.0
    for ch in val_chunks:
        t = torch.tensor([ch], device=device)
        ids, tgt = t[:, :-1], t[:, 1:]
        trust = torch.ones_like(ids)
        s0 = rng.randint(max(1, seq_len // 6), max(2, seq_len // 3))
        s1 = rng.randint(max(s0 + 1, seq_len // 2), max(s0 + 2, (3 * seq_len) // 4))
        trust[:, s0:s1] = 0
        a, b = masked_loss(model, ids, trust, tgt, trust.float(), amp_dtype, device)
        tot, n = tot + a, n + b
    return round(tot / n, 4)


def insert_case(doc: list[int], foreign: list[int], m: int, device):
    """P + F[:m] + C, trust 1/0/1; targets for C predict the next token of the same document."""
    P, C, nxt = doc[:P_LEN], doc[P_LEN:P_LEN + C_LEN], doc[P_LEN + 1:P_LEN + C_LEN + 1]
    Fm = foreign[:m]
    ids = torch.tensor([P + Fm + C], device=device)
    trust = torch.tensor([[1] * P_LEN + [0] * m + [1] * C_LEN], device=device)
    tgt = torch.tensor([[0] * (P_LEN + m) + nxt], device=device)
    keep = torch.tensor([[0.0] * (P_LEN + m) + [1.0] * C_LEN], device=device)
    return ids, trust, tgt, keep


@torch.no_grad()
def insert_losses(model, val_chunks, device, amp_dtype):
    out = {}
    docs = [c for c in val_chunks if len(c) >= P_LEN + C_LEN + 1]
    for m in INSERT_M:
        tot, n = 0.0, 0.0
        for i, d in enumerate(docs):
            foreign = docs[(i + 7) % len(docs)]
            ids, trust, tgt, keep = insert_case(d, foreign, m, device)
            a, b = masked_loss(model, ids, trust, tgt, keep, amp_dtype, device)
            tot, n = tot + a, n + b
        out[str(m)] = round(tot / n, 4)
    return out


def exactness(model, val_chunks, device, arm):
    """fp32 checks on real text: gradient leak, content shift, length shift."""
    model = model.float().eval()
    docs = [c for c in val_chunks if len(c) >= P_LEN + C_LEN + 1][:8]
    vocab = model.cfg.vocab_size
    g = torch.Generator().manual_seed(77)
    grad_max, content, length_single, length_exact = 0.0, 0.0, 0.0, 0.0
    for i, d in enumerate(docs):
        foreign = docs[(i + 3) % len(docs)]
        ids64, tr64, _, _ = insert_case(d, foreign, 64, device)
        ids256, tr256, _, _ = insert_case(d, [6 + (x * 7919) % (vocab - 6) for x in foreign], 256, device)
        # gradient leak
        cap = {}

        def hook(_m, _i, o):
            o.retain_grad()
            cap["e"] = o
        h = model.tok_emb.register_forward_hook(hook)
        with torch.enable_grad():
            lg = model(ids64, tr64)
            w = torch.randn(lg.shape, generator=g).to(device)
            (lg * w * tr64[..., None]).sum().backward()
        h.remove()
        model.zero_grad(set_to_none=True)
        grad_max = max(grad_max, cap["e"].grad[0][tr64[0] == 0].abs().max().item())
        with torch.no_grad():
            base = lg.detach()[0][tr64[0].bool()]
            noise = torch.randint(6, vocab, ids64.shape, generator=g).to(device)
            scr = model(torch.where(tr64.bool(), ids64, noise), tr64)[0][tr64[0].bool()]
            content = max(content, (base - scr).abs().max().item())
            alt = model(ids256, tr256)[0][tr256[0].bool()]
            length_single = max(length_single, (base - alt).abs().max().item())
            if arm == "trusted_pos":
                e1 = model.trusted_logits_exact(ids64, tr64)[0]
                e2 = model.trusted_logits_exact(ids256, tr256)[0]
                length_exact = max(length_exact, (e1 - e2).abs().max().item())
    res = {"grad_leak": grad_max, "content_shift": content, "length_shift": length_single}
    if arm == "trusted_pos":
        res["length_shift_exact_path"] = length_exact
    return res


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    amp_dtype, _ = get_amp_dtype(device)
    tok = Tokenizer.from_file(str(REPO / args.tokenizer))
    preset = SLM_PRESETS[args.size].copy()
    preset["max_seq_len"] = max(preset["max_seq_len"], args.seq_len)
    cfg = SLMConfig(vocab_size=tok.get_vocab_size(), grad_checkpoint=args.grad_checkpoint, **preset)
    model = ARMS[args.arm](cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    decay = [p for p in model.parameters() if p.ndim >= 2]
    nodecay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    steps = max(1, args.tokens // tokens_per_step)
    warmup = max(1, int(0.02 * steps))
    leak0 = verify_ifc_zero_leak(model, device)
    val_chunks = build_val_chunks(tok, seq_len=args.seq_len, val_docs=80, max_chunks=48)
    stream = stream_train_batches(tok, seq_len=args.seq_len, batch_size=args.batch_size, skip_docs=200,
                                  state_box=None, seed=args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"=== {args.arm} seed={args.seed} | {n_params/1e6:.2f}M params | {steps} steps x {tokens_per_step} tok "
          f"= {steps * tokens_per_step:,} tokens | untrusted-span batches p=0.25 ===", flush=True)
    history, t0, tokens = [], time.time(), 0
    for step in range(steps):
        lr = get_lr(step, warmup, steps, args.lr, args.lr * 0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        for _ in range(args.grad_accum):
            x, y, tr = (t.to(device) for t in next(stream))
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x, tr)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            (loss / args.grad_accum).backward()
            acc += loss.item() / args.grad_accum
            tokens += x.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.eval_every == 0 or step + 1 == steps:
            v = evaluate_val_ppl(model, val_chunks, device, batch_size=4)
            rec = {"step": step + 1, "tokens": tokens, "train_loss": round(acc, 4), **v,
                   "tok_s": int(tokens / max(1e-6, time.time() - t0))}
            history.append(rec)
            print(f"  step {step + 1}/{steps} train={acc:.4f} val={v['val_loss']:.4f} ppl={v['val_ppl']:.1f} {rec['tok_s']:,} tok/s", flush=True)
    train_sec = round(time.time() - t0, 1)
    peak = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1) if device.type == "cuda" else 0.0
    model.eval()
    val = evaluate_val_ppl(model, val_chunks, device, batch_size=4)
    res = {
        "arm": args.arm, "seed": args.seed, "size": args.size, "params": n_params, "seq_len": args.seq_len,
        "tokens": tokens, "steps": steps, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
        "lr": args.lr, "warmup_steps": warmup, "train_sec": train_sec, "tok_s": int(tokens / max(1e-6, train_sec)),
        "peak_vram_mb": peak, "leak_before": leak0, "leak_after": verify_ifc_zero_leak(model, device),
        **val,
        "relabel_trusted_loss": relabel_loss(model, val_chunks, device, amp_dtype, args.seq_len),
        "insert_loss": insert_losses(model, val_chunks, device, amp_dtype),
        "history": history,
    }
    if args.save_weights:
        wdir = OUT_DIR / "ckpt"
        wdir.mkdir(parents=True, exist_ok=True)
        torch.save({"config": cfg.__dict__, "arm": args.arm, "model": model.state_dict()}, wdir / f"{args.arm}_s{args.seed}.pt")
    res.update(exactness(model, val_chunks, device, args.arm))
    out = OUT_DIR / "runs" / f"{args.arm}_s{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {rel(out)} | val_ppl={res['val_ppl']} | insert={res['insert_loss']} | grad_leak={res['grad_leak']} "
          f"content_shift={res['content_shift']} length_shift={res['length_shift']:.4g}"
          + (f" length_shift_exact_path={res['length_shift_exact_path']}" if 'length_shift_exact_path' in res else ""), flush=True)


def summarize():
    rows = [json.loads(p.read_text()) for p in sorted((OUT_DIR / "runs").glob("*.json"))]
    keys = ["val_loss", "val_ppl", "relabel_trusted_loss", "grad_leak", "content_shift", "length_shift",
            "length_shift_exact_path", "train_sec", "tok_s", "peak_vram_mb"]
    arms = {}
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        s = {"seeds": [r["seed"] for r in rs], "tokens": rs[0]["tokens"]}
        for k in keys:
            vals = [r[k] for r in rs if k in r]
            if vals:
                s[k] = {"mean": round(sum(vals) / len(vals), 6), "min": min(vals), "max": max(vals)}
        for m in INSERT_M:
            vals = [r["insert_loss"][str(m)] for r in rs]
            s[f"insert_loss_m{m}"] = {"mean": round(sum(vals) / len(vals), 4), "min": min(vals), "max": max(vals)}
        arms[arm] = s
    env = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__}
    out = {
        "script": "src/slm/exp_trusted_positions.py",
        "what": "standard RoPE positions vs trusted-only positions; same preset, data, trust scheme, budget, seeds",
        "trust_scheme": "pretrain_stream.stream_train_batches: per batch p=0.25, one untrusted span [s0,s1), "
                        "s0 in [L/6, L/3], s1 in [L/2, 3L/4]",
        "insert_eval": f"trusted prefix {P_LEN} + foreign untrusted span of m tokens + trusted continuation {C_LEN}; loss on continuation",
        "environment": env,
        "summary": arms,
        "runs": [{k: v for k, v in r.items() if k != "history"} for r in rows],
    }
    path = OUT_DIR / "metrics.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {rel(path)}")
    for arm, s in arms.items():
        print(arm, {k: (v["mean"] if isinstance(v, dict) else v) for k, v in s.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), default="standard")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", default="35m", choices=list(SLM_PRESETS))
    ap.add_argument("--tokenizer", default="experiments/slm_prod/tokenizer_32k.json")
    ap.add_argument("--tokens", type=int, default=20_000_000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--save-weights", action="store_true")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        return summarize()
    if args.all:
        for seed in [int(s) for s in args.seeds.split(",")]:
            for arm in ARMS:
                args.arm, args.seed = arm, seed
                run(args)
        return summarize()
    run(args)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # the HF streaming thread can crash interpreter shutdown; same exit as pretrain_stream.py
