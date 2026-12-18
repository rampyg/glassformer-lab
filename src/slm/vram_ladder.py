"""Measure how big a GlassFormer-SLM fits on this GPU, and re-check IFC leakage at each size.

For each preset: build the model at a 32,768 vocab, run a few BF16 + gradient-checkpointing +
FP32 AdamW training steps on random tokens (half the sequence tagged untrusted), and record
peak allocated VRAM, tokens per second, and the IFC leak check before and after the steps.

The desktop and driver also use VRAM, so a model can start paging into shared system RAM before
its own peak reaches the card's total. The clearer sign is throughput: tokens per parameter per
second falls off a cliff. Each row reports that ratio against the smallest size.

    python src/slm/vram_ladder.py                      # 10m..500m, a few minutes on an RTX 5060 8 GB
    python src/slm/vram_ladder.py --sizes 10m,100m     # subset
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import SLMConfig, SLM_PRESETS, GlassFormerSLM  # noqa: E402
from pretrain_stream import get_amp_dtype, verify_ifc_zero_leak  # noqa: E402

# Two sizes past the 400m preset, same width, more layers, to find where the card runs out.
LADDER_PRESETS: dict[str, dict] = dict(SLM_PRESETS)
LADDER_PRESETS["450m"] = dict(dim=1280, n_layers=24, n_heads=20, n_kv_heads=4, max_seq_len=2048)
LADDER_PRESETS["500m"] = dict(dim=1280, n_layers=28, n_heads=20, n_kv_heads=4, max_seq_len=2048)
DEFAULT_SIZES = "10m,35m,100m,250m,400m,450m,500m"


def measure(size: str, vocab: int, batch: int, seq_len: int, steps: int, warmup: int,
            device: torch.device) -> dict:
    torch.manual_seed(0)
    preset = dict(LADDER_PRESETS[size])
    preset["max_seq_len"] = max(preset["max_seq_len"], seq_len)
    cfg = SLMConfig(vocab_size=vocab, grad_checkpoint=True, **preset)
    row: dict = {"preset": size, "vocab": vocab, "batch": batch, "seq_len": seq_len}
    model = opt = None
    try:
        model = GlassFormerSLM(cfg).to(device)
        row["params"] = sum(p.numel() for p in model.parameters())
        row["params_m"] = round(row["params"] / 1e6, 2)
        row["leak_before"] = verify_ifc_zero_leak(model, device)
        model.train()
        amp_dtype, _ = get_amp_dtype(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        trust = torch.ones(batch, seq_len, dtype=torch.long, device=device)
        trust[:, seq_len // 4: 3 * seq_len // 4] = 0
        timed_tokens, t0 = 0, None
        for step in range(steps):
            if step == warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
            x = torch.randint(6, vocab, (batch, seq_len + 1), device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(x[:, :-1], trust)
                loss = F.cross_entropy(logits.float().reshape(-1, vocab), x[:, 1:].reshape(-1))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step >= warmup:
                timed_tokens += batch * seq_len
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        secs = time.perf_counter() - t0
        row["tok_per_sec"] = int(timed_tokens / secs)
        row["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else 0.0
        row["leak_after"] = verify_ifc_zero_leak(model, device)
        row["status"] = "OK"
    except torch.cuda.OutOfMemoryError:
        row["status"] = "OOM"
    finally:
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default=DEFAULT_SIZES)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "experiments" / "slm_vram_ladder" / "metrics.json"))
    args = ap.parse_args()

    device = torch.device(args.device)
    env = {"torch": torch.__version__, "python": platform.python_version(), "device": str(device)}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env.update(gpu=props.name, gpu_total_mb=round(props.total_memory / 2**20, 1))
    rows = []
    for size in [s.strip() for s in args.sizes.split(",") if s.strip()]:
        row = measure(size, args.vocab, args.batch, args.seq_len, args.steps, args.warmup, device)
        row["peak_above_card_total"] = bool(device.type == "cuda" and row.get("peak_vram_mb", 0) > env["gpu_total_mb"])
        rows.append(row)
        print(f"{size:>5} | {row.get('params_m', '?'):>7}M | {row['status']:>3} | "
              f"peak {row.get('peak_vram_mb', '-')} MB | {row.get('tok_per_sec', '-')} tok/s | "
              f"leak {row.get('leak_before', '-')} -> {row.get('leak_after', '-')}"
              + (" | peak above card total" if row["peak_above_card_total"] else ""), flush=True)
    ok = [r for r in rows if r["status"] == "OK"]
    if ok:
        base = ok[0]["tok_per_sec"] * ok[0]["params"]
        for r in ok:
            r["relative_throughput"] = round(r["tok_per_sec"] * r["params"] / base, 3)
    out = Path(args.out).resolve()
    repo = Path(__file__).resolve().parents[2]
    shown = str(out.relative_to(repo)) if out.is_relative_to(repo) else out.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args) | {"out": shown}, "environment": env, "rows": rows}, indent=2))
    print(f"Saved -> {shown}")


if __name__ == "__main__":
    main()
