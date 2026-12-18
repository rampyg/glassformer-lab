"""
Post-hoc diagnostics (added after the results; they never change the verdict; PROTOCOL.md Deviations D2).

    python -m src.v2.diagnostics

1. Tool-name validity: of the tool names each LM arm wrote on held-out suites, the share that are real
   tools of that suite (read from the raw outputs; repeated keys counted once per output).
2. In-sample check: each fold's seed-0 fine-tuned SmolLM2 compiles the user tasks of its own three
   TRAINING suites (unaugmented prompts it saw variants of in training), scored with the same metrics.
   This separates "cannot learn the format at all" from "does not transfer to unseen tools".
Writes experiments/v2_test1/diagnostics_post_hoc.json.
"""
from __future__ import annotations

import json
import re

import torch

from src.v2.data import ROOT, SUITES, suites, tool_block, tool_params
from src.v2 import lm_compile as L
from src.v2.metrics import score_suite, summarise

OUT = ROOT / "experiments" / "v2_test1"
KEY = re.compile(r'"([^"]+)"\s*:\s*\{')


def name_validity() -> dict:
    S = suites()
    res = {}
    arms = {"rival_7b": [OUT / "arms" / "rival"], "smol_zeroshot": [OUT / "arms" / "smol_zeroshot"],
            "smol_ft": [OUT / "arms" / "smol_ft" / f"s{s}" for s in (0, 1, 2)]}
    for arm, dirs in arms.items():
        real = total = 0
        for d in dirs:
            for sn in SUITES:
                names = set(tool_params(S[sn]["tools"]))
                for line in (d / f"{sn}.jsonl").read_text().splitlines():
                    raw = json.loads(line)["raw"]
                    emitted = {k for k in KEY.findall(raw) if k != "tools"}
                    total += len(emitted)
                    real += len(emitted & names)
        res[arm] = {"tool_names_emitted": total, "real_tool_names": real,
                    "real_share_pct": round(100 * real / total, 1) if total else None}
    return res


def in_sample() -> dict:
    S = suites()
    res = {}
    for fold in SUITES:
        tok, model = L.load("smol135m")
        sd = torch.load(OUT / "ckpt" / f"smol_ft_{fold}_s0.pt", map_location="cuda", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in sd.items()})
        model.eval()
        counts, names_real, names_total = [], 0, 0
        for sn in [s for s in SUITES if s != fold]:
            s = S[sn]
            tb, tp = tool_block(s["tools"]), tool_params(s["tools"])
            pols = {}
            for t in s["user_tasks"]:
                r = L.compile_one("smol135m", tok, model, tb, t["prompt"], tp, autocast=True)
                pols[t["id"]] = r["policy"]
                emitted = {k for k in KEY.findall(r["raw"]) if k != "tools"}
                names_total += len(emitted)
                names_real += len(emitted & set(tp))
            counts.append(score_suite(s, pols))
        summ = summarise(counts)
        res[f"fold_{fold}_s0_on_training_suites"] = {
            "task_coverage_pct": summ["task_coverage_pct"], "task_ci95": summ["task_ci95"],
            "attack_coverage_pct": summ["attack_coverage_pct"], "tools_only_coverage_pct": summ["tools_only_coverage_pct"],
            "n_tasks": summ["task_n"], "real_tool_name_share_pct": round(100 * names_real / max(1, names_total), 1)}
        print(fold, json.dumps(res[f"fold_{fold}_s0_on_training_suites"]), flush=True)
        del model
        torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    out = {"note": "post hoc; does not change the verdict (PROTOCOL.md Deviations D2)",
           "heldout_tool_name_validity": name_validity()}
    print(json.dumps(out["heldout_tool_name_validity"]))
    out["in_sample_training_suites"] = in_sample()
    (OUT / "diagnostics_post_hoc.json").write_text(json.dumps(out, indent=1))
