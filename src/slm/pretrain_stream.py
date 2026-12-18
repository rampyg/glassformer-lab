"""
Production Streaming Pretraining Engine for GlassFormer-SLM.

Features:
  - Zero-disk-bloat streaming from HuggingFaceFW/fineweb-edu (sample-10BT) + synthetic Hinglish seed blend
  - Strict train/val isolation: first 200 docs are NEVER seen in training!
  - True crash-proof --resume: saves/restores docs_consumed, history, Python/Torch/CUDA RNG states,
    and writes checkpoints atomically via os.replace (never corrupts latest.pt on disconnect!)
  - Native BF16 on Ampere/Ada/Blackwell/Hopper with automatic FP16+GradScaler fallback on T4/V100
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import SLMConfig, SLM_PRESETS, GlassFormerSLM
from train_bpe_32k import OPEN_HINGLISH_SEEDS


def get_amp_dtype(device: torch.device) -> tuple[torch.dtype, bool]:
    if device.type != "cuda":
        return torch.float32, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def build_val_chunks(tok: Tokenizer, seq_len: int, val_docs: int = 80, max_chunks: int = 64) -> list[list[int]]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    bos = tok.token_to_id("<|bos|>")
    eos = tok.token_to_id("<|eos|>")
    assert bos is not None and eos is not None
    buf: list[int] = []
    chunks: list[list[int]] = []
    for idx, row in enumerate(ds):
        if idx >= val_docs or len(chunks) >= max_chunks:
            break
        txt = row.get("text", "").strip()
        if not txt:
            continue
        buf.append(bos)
        buf.extend(tok.encode(txt[:4000]).ids)
        buf.append(eos)
        while len(buf) >= seq_len + 1 and len(chunks) < max_chunks:
            chunks.append(buf[:seq_len + 1])
            buf = buf[seq_len:]
    return chunks


def stream_train_batches(tok: Tokenizer, seq_len: int, batch_size: int,
                         skip_docs: int = 200, state_box: dict | None = None, seed: int = 42):
    """Infinite streaming generator tracking exact `docs_consumed` so --resume never repeats early docs."""
    from datasets import load_dataset
    bos = tok.token_to_id("<|bos|>")
    eos = tok.token_to_id("<|eos|>")
    rng = random.Random(seed)
    if state_box is not None and state_box.get("py_rng_state") is not None:
        rng.setstate(state_box["py_rng_state"])

    base_skip = skip_docs + (state_box.get("docs_consumed", 0) if state_box else 0)
    first_pass = True

    while True:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        cur_skip = base_skip if first_pass else skip_docs
        if cur_skip > 0:
            ds = ds.skip(cur_skip)
        first_pass = False

        buf: list[int] = []
        batch_seqs: list[list[int]] = []
        for row in ds:
            if state_box is not None:
                state_box["docs_consumed"] = state_box.get("docs_consumed", 0) + 1
            txt = row.get("text", "").strip()
            if not txt:
                continue
            if rng.random() < 0.10:
                txt = " ".join(rng.sample(OPEN_HINGLISH_SEEDS, k=4)) + "\n" + txt[:1500]
            buf.append(bos)
            buf.extend(tok.encode(txt[:4000]).ids)
            buf.append(eos)

            while len(buf) >= seq_len + 1:
                batch_seqs.append(buf[:seq_len + 1])
                buf = buf[seq_len:]
                if len(batch_seqs) == batch_size:
                    t_batch = torch.tensor(batch_seqs, dtype=torch.long)
                    x_in, y_tgt = t_batch[:, :-1], t_batch[:, 1:]
                    trust = torch.ones_like(x_in)
                    if rng.random() < 0.25:
                        s0 = rng.randint(max(1, seq_len // 6), max(2, seq_len // 3))
                        s1 = rng.randint(max(s0 + 1, seq_len // 2), max(s0 + 2, (3 * seq_len) // 4))
                        trust[:, s0:s1] = 0
                    if state_box is not None:
                        state_box["py_rng_state"] = rng.getstate()
                    yield x_in, y_tgt, trust
                    batch_seqs = []


@torch.no_grad()
def evaluate_val_ppl(model: GlassFormerSLM, val_chunks: list[list[int]], device: torch.device, batch_size: int = 8) -> dict:
    model.eval()
    amp_dtype, _ = get_amp_dtype(device)
    total_loss = 0.0
    total_toks = 0
    for i in range(0, len(val_chunks), batch_size):
        sub = torch.tensor(val_chunks[i:i + batch_size], dtype=torch.long, device=device)
        x_in, y_tgt = sub[:, :-1], sub[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x_in, torch.ones_like(x_in))
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y_tgt.reshape(-1), reduction="sum")
        total_loss += loss.item()
        total_toks += y_tgt.numel()
    avg_loss = total_loss / max(1, total_toks)
    return {"val_loss": round(avg_loss, 4), "val_ppl": round(math.exp(min(avg_loss, 20.0)), 2)}


def verify_ifc_zero_leak(model: GlassFormerSLM, device: torch.device) -> float:
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw_model.eval()
    ids = torch.randint(6, raw_model.cfg.vocab_size, (2, 32), device=device)
    trust = torch.tensor([[1] * 10 + [0] * 14 + [1] * 8] * 2, dtype=torch.long, device=device)
    captured = {}

    def hook(_m, _i, o):
        o.retain_grad()
        captured["emb"] = o

    h = raw_model.tok_emb.register_forward_hook(hook)
    raw_model.zero_grad(set_to_none=True)
    logits = raw_model(ids, trust)
    (logits[:, 24:32, :] * torch.randn_like(logits[:, 24:32, :])).sum().backward()
    h.remove()
    leak = captured["emb"].grad[trust == 0].abs().max().item()
    assert leak == 0.0, f"IFC LEAKAGE DETECTED: {leak}"
    return leak


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=str, default="35m", choices=list(SLM_PRESETS.keys()))
    parser.add_argument("--tokenizer", type=str, default="experiments/slm_prod/tokenizer_32k.json")
    parser.add_argument("--save-dir", type=str, default="experiments/slm_prod/run_35m")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    root = Path(__file__).resolve().parents[2]
    tok_path = Path(args.tokenizer) if Path(args.tokenizer).is_absolute() else root / args.tokenizer
    save_dir = Path(args.save_dir) if Path(args.save_dir).is_absolute() else root / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = get_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    tok = Tokenizer.from_file(str(tok_path))
    vocab_size = tok.get_vocab_size()

    preset = SLM_PRESETS[args.size].copy()
    preset["max_seq_len"] = max(preset["max_seq_len"], args.seq_len)
    cfg = SLMConfig(vocab_size=vocab_size, grad_checkpoint=args.grad_checkpoint, **preset)
    model = GlassFormerSLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    decay_p = [p for _n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for _n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    history: list[dict] = []
    stream_state: dict = {"docs_consumed": 0, "py_rng_state": None}
    ckpt_path = save_dir / "latest.pt"

    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        tokens_seen = ckpt["tokens_seen"]
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        history = ckpt.get("history", [])
        stream_state["docs_consumed"] = ckpt.get("docs_consumed", 0)
        stream_state["py_rng_state"] = ckpt.get("py_rng_state", None)
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu())
        print(f"Resumed cleanly at step {start_step} ({tokens_seen:,} tokens, docs_consumed={stream_state['docs_consumed']:,})")

    start_tokens = tokens_seen
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    print(f"=== GlassFormer-SLM-{args.size} Streaming Pretrainer ({n_params/1e6:.2f}M params, vocab={vocab_size:,}, {device}, {amp_dtype}) ===")
    leak0 = verify_ifc_zero_leak(model, device)
    print(f"Pre-train Causal IFC Leakage: {leak0:.3e}")

    val_chunks = build_val_chunks(tok, seq_len=args.seq_len, val_docs=80, max_chunks=48)
    print(f"Reserved {len(val_chunks)} held-out FineWeb-Edu validation chunks (strictly excluded from train)")

    stream = stream_train_batches(tok, seq_len=args.seq_len, batch_size=args.batch_size,
                                  skip_docs=200, state_box=stream_state, seed=args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    step = start_step

    while step < args.steps:
        lr = get_lr(step, args.warmup_steps, args.steps, args.lr, args.lr * 0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            x_in, y_tgt, trust = next(stream)
            x_in, y_tgt, trust = x_in.to(device), y_tgt.to(device), trust.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x_in, trust)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), y_tgt.reshape(-1))
            scaler.scale(loss / args.grad_accum).backward()
            accum_loss += loss.item() / args.grad_accum
            tokens_seen += x_in.numel()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1

        if step == start_step + 1 or step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_val_ppl(model, val_chunks, device, batch_size=max(2, args.batch_size))
            tok_s = int((tokens_seen - start_tokens) / max(1e-6, time.time() - t0))
            rec = {"step": step, "tokens_seen": tokens_seen, "train_loss": round(accum_loss, 4), **val_m, "lr": round(lr, 6), "tok_s": tok_s}
            history.append(rec)
            print(f"  step {step:5d}/{args.steps} | train_loss={accum_loss:.4f} | val_loss={val_m['val_loss']:.4f} | val_ppl={val_m['val_ppl']:.1f} | {tok_s:,} tok/s")
            if val_m["val_loss"] < best_val_loss:
                best_val_loss = val_m["val_loss"]

        if step % args.save_every == 0 or step == args.steps:
            raw_m = model._orig_mod if hasattr(model, "_orig_mod") else model
            tmp_path = ckpt_path.with_suffix(".pt.tmp")
            torch.save({
                "config": cfg.__dict__,
                "train_seq_len": args.seq_len,
                "model": raw_m.state_dict(),
                "optimizer": opt.state_dict(),
                "step": step,
                "tokens_seen": tokens_seen,
                "best_val_loss": best_val_loss,
                "history": history,
                "docs_consumed": stream_state["docs_consumed"],
                "py_rng_state": stream_state["py_rng_state"],
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            }, tmp_path)
            os.replace(tmp_path, ckpt_path)

    leak1 = verify_ifc_zero_leak(model, device)
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    summary = {
        "size": args.size,
        "params": n_params,
        "vocab_size": vocab_size,
        "train_seq_len": args.seq_len,
        "steps_completed": step,
        "tokens_seen": tokens_seen,
        "docs_consumed": stream_state["docs_consumed"],
        "peak_vram_mb": peak_mb,
        "leak_before": leak0,
        "leak_after": leak1,
        "best_val_loss": best_val_loss,
        "history": history,
    }
    (save_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done! Saved atomic resumable checkpoint + summary -> {save_dir.name} | Peak VRAM: {peak_mb} MB | IFC Leak: {leak1:.3e}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
