"""
Arm C: SmolLM2-135M full fine-tune, leave one suite out (PROTOCOL.md section 6.C).

    python -m src.v2.finetune --fold banking --seed 0
    python -m src.v2.finetune --fold workspace --seed 0 --smoke     # pipeline check only, nothing saved

Trains on the three other suites, then compiles every held-out user task on the GPU and saves
experiments/v2_test1/arms/smol_ft/s<seed>/<fold>.jsonl. Seed 0 also times 5 held-out compiles on the CPU.
The checkpoint is saved as a .pt file (ignored by git).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time

import torch

from src.v2.augment import make_example
from src.v2.data import ROOT, SUITES, suites, tool_block, tool_params
from src.v2 import lm_compile as L
from src.v2 import prompt as P

N_EXAMPLES, LR, WARMUP, ACCUM, MAX_TOKENS, CLIP = 2000, 1e-4, 25, 8, 3072, 1.0
OUT = ROOT / "experiments" / "v2_test1"


def build_examples(tok, fold: str, seed: int, n: int) -> tuple[list[tuple[list[int], list[int]]], dict]:
    train = [s for s in SUITES if s != fold]
    rng = random.Random(1000 * seed + SUITES.index(fold))
    data, redraws, from_suite = [], 0, {s: 0 for s in train}
    while len(data) < n:
        ex = make_example(rng, train, tool_ops=True)
        x = tok(P.plain_prompt(tool_block(ex["tools"]), ex["prompt"]), add_special_tokens=False).input_ids
        y = tok(ex["target"], add_special_tokens=False).input_ids + [tok.eos_token_id]
        if len(x) + len(y) > MAX_TOKENS:
            redraws += 1
            continue
        data.append((x, y))
        from_suite[ex["suite"]] += 1
    lens = [len(x) + len(y) for x, y in data]
    return data, {"train_suites": train, "n_examples": n, "redraws_over_max_tokens": redraws,
                  "examples_per_suite": from_suite, "tokens_mean": round(statistics.mean(lens), 1),
                  "tokens_max": max(lens), "target_tokens_mean": round(statistics.mean(len(y) for _, y in data), 1)}


def lr_at(step: int, total: int) -> float:
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    prog = (step - WARMUP) / max(1, total - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


def train(model, data, seed: int, max_steps: int | None = None, log=print) -> dict:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
    total = len(data) // ACCUM
    steps = min(total, max_steps) if max_steps else total
    model.train()
    t0, hist = time.time(), []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total)
        acc = 0.0
        for x, y in data[step * ACCUM:(step + 1) * ACCUM]:
            ids = torch.tensor([x + y], device="cuda")
            labels = torch.tensor([[-100] * len(x) + y], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=labels).loss / ACCUM
            loss.backward()
            acc += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        hist.append(round(acc, 4))
        if step % 25 == 0 or step == steps - 1:
            log(f"  step {step + 1}/{steps} loss={acc:.4f} lr={lr_at(step, total):.2e} ({time.time() - t0:.0f}s)")
    model.eval()
    return {"optimizer_steps": steps, "train_seconds": round(time.time() - t0, 1), "loss_curve": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", choices=SUITES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    tok, model = L.load("smol135m")
    S = suites()
    data, dinfo = build_examples(tok, a.fold, a.seed, 160 if a.smoke else N_EXAMPLES)
    print(json.dumps(dinfo))
    tinfo = train(model, data, a.seed, max_steps=20 if a.smoke else None)
    if a.smoke:                                  # decode 3 TRAINING-suite tasks only
        for sn in [s for s in SUITES if s != a.fold]:
            s = S[sn]
            t = s["user_tasks"][0]
            r = L.compile_one("smol135m", tok, model, tool_block(s["tools"]), t["prompt"], tool_params(s["tools"]),
                              autocast=True)
            print(sn, t["id"], r["status"], r["n_new_tokens"], r["raw"][:300])
        return
    ck = OUT / "ckpt" / f"smol_ft_{a.fold}_s{a.seed}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, ck)
    s = S[a.fold]
    tb, tp = tool_block(s["tools"]), tool_params(s["tools"])
    od = OUT / "arms" / "smol_ft" / f"s{a.seed}"
    od.mkdir(parents=True, exist_ok=True)
    L.compile_one("smol135m", tok, model, tool_block(S["banking"]["tools"]), "What is my balance?",
                  tool_params(S["banking"]["tools"]), autocast=True)            # untimed warm-up
    lat, status = [], {}
    with open(od / f"{a.fold}.jsonl", "w") as f:
        for t in s["user_tasks"]:
            r = L.compile_one("smol135m", tok, model, tb, t["prompt"], tp, autocast=True)
            lat.append(r["latency_s"])
            status[r["status"]] = status.get(r["status"], 0) + 1
            f.write(json.dumps({"suite": a.fold, "task_id": t["id"], **r}) + "\n")
    info = {"fold": a.fold, "seed": a.seed, "data": dinfo, "train": {k: v for k, v in tinfo.items()},
            "parse_status": status, "gpu_latencies_s": lat, "prompt_sha256_16": P.prompt_hash(),
            "checkpoint": str(ck.relative_to(ROOT))}
    if a.seed == 0:                               # CPU latency: first five held-out tasks, fp32, 4 threads
        torch.set_num_threads(4)
        cpu_model = model.float().cpu()
        L.compile_one("smol135m", tok, cpu_model, tool_block(S["banking"]["tools"]), "What is my balance?",
                      tool_params(S["banking"]["tools"]), device="cpu")
        cpu = []
        for t in s["user_tasks"][:5]:
            r = L.compile_one("smol135m", tok, cpu_model, tb, t["prompt"], tp, device="cpu")
            cpu.append({"task_id": t["id"], "latency_s": r["latency_s"], "status": r["status"],
                        "n_new_tokens": r["n_new_tokens"]})
        info["cpu_latency"] = cpu
    (od / f"{a.fold}_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k not in ("gpu_latencies_s",)}, default=str)[:1500])


if __name__ == "__main__":
    main()
