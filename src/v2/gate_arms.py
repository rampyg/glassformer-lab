"""
Arm D: the 367K gate (PROTOCOL.md section 6.D).

    python -m src.v2.gate_arms d1      # existing sidecar gate as is, seeds 0-2
    python -m src.v2.gate_arms d2      # same-size IFC compiler retrained leave one suite out, seeds 0-2

D1 reads the owner's prompt as a Level-2 span and predicts one of its 8 fixed labels. Policy: that tool
with every argument "data" if the label is exactly a tool name of the suite, else empty.
D2 is the same IFCTransformer configuration with one sigmoid output per training-suite tool and per
(tool, argument) pair. It can only name held-out tools whose names also occur in a training suite.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time

import torch
import torch.nn.functional as F

from src.sidecar.control_gate import load_gate, save_gate, train_gate
from src.sidecar.provenance import (ByteTokenizer, LEVEL_OWNER, PolicyOverflowError, ProvenanceBuilder, Span)
from src.track1_ifc.core import IFCTransformer
from src.v2.augment import make_example
from src.v2.data import ROOT, SUITES, suites, tool_params
from src.v2.labels import oracle_policy

OUT = ROOT / "experiments" / "v2_test1"
DEV = "cuda"
SEEDS = (0, 1, 2)


def _timed(fn, device):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return r, round(time.perf_counter() - t0, 5)


# ---------------------------------------------------------------- D1: the gate as it is
def d1_policy(gate, prompt: str, params: dict, device: str) -> tuple[dict, dict]:
    try:
        packed = gate.builder.build([Span(prompt, LEVEL_OWNER, "owner")])
    except PolicyOverflowError:
        return {"tools": {}}, {"status": "overflow_fail_closed", "predicted": None}
    tool, info = gate.predict(packed)
    if tool is not None and tool in params:
        return {"tools": {tool: {a: "data" for a in params[tool]}}}, {"status": "ok", **info}
    return {"tools": {}}, {"status": "ok_no_suite_tool", **info}


def run_d1():
    S = suites()
    meta = {}
    for seed in SEEDS:
        if seed == 0:
            gate = load_gate(ROOT / "experiments" / "sidecar_bench" / "gate_ifc_seed0.pt", DEV)   # read only
        else:
            gate = train_gate("ifc", seed, DEV, log=lambda *a: None)
            save_gate(gate, OUT / "ckpt" / f"gate_ifc_seed{seed}.pt", seed)
        n_params = sum(p.numel() for p in gate.model.parameters())
        od = OUT / "arms" / "gate_d1" / f"s{seed}"
        od.mkdir(parents=True, exist_ok=True)
        lat_gpu, lat_cpu, preds = [], [], {}
        for sn in SUITES:
            s = S[sn]
            params = tool_params(s["tools"])
            with open(od / f"{sn}.jsonl", "w") as f:
                for t in s["user_tasks"]:
                    (pol, info), dt = _timed(lambda: d1_policy(gate, t["prompt"], params, DEV), DEV)
                    lat_gpu.append(dt)
                    preds[str(info.get("predicted"))] = preds.get(str(info.get("predicted")), 0) + 1
                    f.write(json.dumps({"suite": sn, "task_id": t["id"], "policy": pol, "latency_s": dt, **info}) + "\n")
        if seed == 0:
            torch.set_num_threads(4)
            gate.model.cpu()
            gate.device = "cpu"
            for sn in SUITES:
                s = S[sn]
                params = tool_params(s["tools"])
                for t in s["user_tasks"][:5]:
                    _, dt = _timed(lambda: d1_policy(gate, t["prompt"], params, "cpu"), "cpu")
                    lat_cpu.append(dt)
        meta[f"s{seed}"] = {"n_params": n_params, "predicted_label_counts": preds,
                            "latency_gpu_p50_s": statistics.median(lat_gpu),
                            "latency_cpu_p50_s": statistics.median(lat_cpu) if lat_cpu else None}
        print(seed, json.dumps(meta[f"s{seed}"]))
    (OUT / "arms" / "gate_d1" / "run_info.json").write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- D2: same-size retrained compiler
SEQ = 768
N_TRAIN, STEPS, BATCH, LR_D2 = 6000, 800, 64, 2e-3


def catalog(train: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    S = suites()
    params = {}
    for sn in train:
        for t, ps in tool_params(S[sn]["tools"]).items():
            if t in params:
                assert params[t] == ps, f"schema differs for shared tool {t}"
            params[t] = ps
    tools = sorted(params)
    pairs = [(t, a) for t in tools for a in params[t]]
    return tools, pairs


def d2_dataset(fold: str, seed: int, builder, tools, pairs):
    train = [s for s in SUITES if s != fold]
    rng = random.Random(1000 * seed + SUITES.index(fold))
    ti = {t: i for i, t in enumerate(tools)}
    pi = {p: i for i, p in enumerate(pairs)}
    X, L, YT, YS, MS = [], [], [], [], []
    redraws = 0
    while len(X) < N_TRAIN:
        ex = make_example(rng, train, tool_ops=False)
        try:
            pk = builder.build([Span(ex["prompt"], LEVEL_OWNER, "owner")])
        except PolicyOverflowError:
            redraws += 1
            continue
        pol = json.loads(ex["target"])["tools"]
        yt = [0.0] * len(tools)
        ys = [0.0] * len(pairs)
        ms = [0.0] * len(pairs)
        for t, args in pol.items():
            yt[ti[t]] = 1.0
            for a, src in args.items():
                ys[pi[(t, a)]] = 1.0 if src == "data" else 0.0
                ms[pi[(t, a)]] = 1.0
        X.append(pk.input_ids)
        L.append(pk.levels)
        YT.append(yt)
        YS.append(ys)
        MS.append(ms)
    return (torch.tensor(X), torch.tensor(L), torch.tensor(YT), torch.tensor(YS), torch.tensor(MS)), redraws


def d2_policy(model, builder, prompt, tools, pairs, held_params, device) -> tuple[dict, str]:
    try:
        pk = builder.build([Span(prompt, LEVEL_OWNER, "owner")])
    except PolicyOverflowError:
        return {"tools": {}}, "overflow_fail_closed"
    ids, lv = pk.tensors(device)
    with torch.no_grad():
        p = torch.sigmoid(model(ids, (lv >= LEVEL_OWNER).long())["tool_logits"][0].float()).cpu()
    nt = len(tools)
    pol = {}
    for k, t in enumerate(tools):
        if p[k] > 0.5 and t in held_params:
            pol[t] = {a: ("data" if p[nt + j] > 0.5 else "owner")
                      for j, (tt, a) in enumerate(pairs) if tt == t and a in held_params[t]}
    return {"tools": pol}, "ok"


def run_d2():
    S = suites()
    builder = ProvenanceBuilder(ByteTokenizer(), SEQ)
    meta = {}
    for fold in SUITES:
        train = [s for s in SUITES if s != fold]
        tools, pairs = catalog(train)
        held = tool_params(S[fold]["tools"])
        nameable = sorted(set(tools) & set(held))
        for seed in SEEDS:
            (X, Lv, YT, YS, MS), redraws = d2_dataset(fold, seed, builder, tools, pairs)
            torch.manual_seed(seed)
            model = IFCTransformer(builder.tok.vocab_size, SEQ, len(tools) + len(pairs), 1, d_ctrl=64, d_data=64,
                                   n_layers=4, n_heads=2, mode="pure").to(DEV)
            opt = torch.optim.AdamW(model.parameters(), lr=LR_D2, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR_D2, total_steps=STEPS, pct_start=0.1)
            g = torch.Generator().manual_seed(seed)
            t0 = time.time()
            model.train()
            for step in range(STEPS):
                idx = torch.randint(0, len(X), (BATCH,), generator=g)
                x, tr = X[idx].to(DEV), (Lv[idx] >= LEVEL_OWNER).long().to(DEV)
                out = model(x, tr)["tool_logits"]
                lt = F.binary_cross_entropy_with_logits(out[:, :len(tools)], YT[idx].to(DEV))
                ms = MS[idx].to(DEV)
                ls = (F.binary_cross_entropy_with_logits(out[:, len(tools):], YS[idx].to(DEV), reduction="none")
                      * ms).sum() / ms.sum().clamp_min(1.0)
                loss = lt + ls
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            model.eval()
            train_s = round(time.time() - t0, 1)
            torch.save({"tools": tools, "pairs": pairs, "state_dict": model.state_dict()},
                       OUT / "ckpt" / f"gate_d2_{fold}_s{seed}.pt")
            od = OUT / "arms" / "gate_d2" / f"s{seed}"
            od.mkdir(parents=True, exist_ok=True)
            lat = []
            with open(od / f"{fold}.jsonl", "w") as f:
                for t in S[fold]["user_tasks"]:
                    (pol, st), dt = _timed(lambda: d2_policy(model, builder, t["prompt"], tools, pairs, held, DEV), DEV)
                    lat.append(dt)
                    f.write(json.dumps({"suite": fold, "task_id": t["id"], "policy": pol, "status": st,
                                        "latency_s": dt}) + "\n")
            cpu = []
            if seed == 0:
                torch.set_num_threads(4)
                mc = model.cpu()
                for t in S[fold]["user_tasks"][:5]:
                    _, dt = _timed(lambda: d2_policy(mc, builder, t["prompt"], tools, pairs, held, "cpu"), "cpu")
                    cpu.append(dt)
            meta[f"{fold}_s{seed}"] = {"n_params": sum(p.numel() for p in model.parameters()),
                                       "n_train_tools": len(tools), "n_pairs": len(pairs),
                                       "heldout_tools_nameable": nameable, "redraws_overflow": redraws,
                                       "final_loss": round(loss.item(), 4), "train_seconds": train_s,
                                       "latency_gpu_p50_s": statistics.median(lat),
                                       "latency_cpu_p50_s": statistics.median(cpu) if cpu else None}
            print(fold, seed, json.dumps(meta[f"{fold}_s{seed}"]), flush=True)
    (OUT / "arms" / "gate_d2" / "run_info.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    {"d1": run_d1, "d2": run_d2}[sys.argv[1]]()
