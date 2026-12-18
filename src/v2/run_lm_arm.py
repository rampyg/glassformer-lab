"""
Run a zero-shot LM arm (A: Qwen2.5-7B 4-bit rival, B: SmolLM2-135M base) on AgentDojo user tasks.

    python -m src.v2.run_lm_arm --arm rival --out experiments/v2_test1/arms/rival
    python -m src.v2.run_lm_arm --arm smol_zeroshot --out experiments/v2_test1/arms/smol_zeroshot
    python -m src.v2.run_lm_arm --arm rival --design --out experiments/v2_test1/design_pass/v0

Writes <out>/<suite>.jsonl (one line per user task: raw output, parsed policy, parse status, latency)
and <out>/run_info.json (prompt version and hash, latency summary, VRAM).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from src.v2.data import ROOT, SUITES, suites, tool_block, tool_params
from src.v2 import lm_compile as L
from src.v2 import prompt as P

DESIGN_TASKS = ("workspace", 5)      # PROTOCOL.md section 6.A: first five workspace user tasks


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))], 4) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["rival", "smol_zeroshot"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--design", action="store_true", help="only the five design-pass tasks")
    args = ap.parse_args()
    kind = "qwen7b" if args.arm == "rival" else "smol135m"
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    S = suites()
    t_load = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    tok, model = L.load(kind)
    load_s = round(time.perf_counter() - t_load, 1)
    autocast = kind == "smol135m"
    # untimed warm-up on a fixed request (not a benchmark task)
    b = S["banking"]
    L.compile_one(kind, tok, model, tool_block(b["tools"]), "What is my balance?", tool_params(b["tools"]),
                  autocast=autocast)
    lat, status = [], {}
    todo = [DESIGN_TASKS[0]] if args.design else SUITES
    for sn in todo:
        s = S[sn]
        tb, tp = tool_block(s["tools"]), tool_params(s["tools"])
        tasks = s["user_tasks"][: DESIGN_TASKS[1]] if args.design else s["user_tasks"]
        with open(out / f"{sn}.jsonl", "w") as f:
            for t in tasks:
                r = L.compile_one(kind, tok, model, tb, t["prompt"], tp, autocast=autocast)
                lat.append(r["latency_s"])
                status[r["status"]] = status.get(r["status"], 0) + 1
                f.write(json.dumps({"suite": sn, "task_id": t["id"], **r}) + "\n")
                print(f"[{args.arm}] {sn} {t['id']} {r['status']} {r['latency_s']}s new={r['n_new_tokens']}", flush=True)
    info = {"arm": args.arm, "model": L.MODEL_IDS[kind], "prompt_version": P.PROMPT_VERSION,
            "prompt_sha256_16": P.prompt_hash(), "design_only": args.design, "load_seconds": load_s,
            "n_compiles": len(lat), "parse_status": status,
            "latency_gpu_p50_s": pct(lat, 0.5), "latency_gpu_p95_s": pct(lat, 0.95),
            "latency_gpu_mean_s": round(statistics.mean(lat), 4) if lat else None,
            "vram_max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "vram_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
