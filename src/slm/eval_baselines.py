"""
Same-harness baselines for the GlassFormer-SLM eval (`eval_baselines.py`).

Published zero-shot numbers for small models come from different harnesses,
prompt formats and normalizations, so they are not directly comparable with
`eval_slm.py`. This script runs public Hugging Face checkpoints through the
exact scoring functions in `eval_slm.py` (same datasets, same first-N items,
same prompt format, same mean-log-prob-per-token choice rule), so the numbers
line up item for item with the GlassFormer eval report.

It only imports from `eval_slm.py`; it does not change it.

Usage:
  python src/slm/eval_baselines.py                      # first 500 items, default model list
  python src/slm/eval_baselines.py --full gpt2          # also score gpt2 on the full splits
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_slm import eval_arc_easy, eval_hellaswag, eval_piqa  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

# (label, hf_id, revision)
DEFAULT_MODELS = [
    ("gpt2-124m", "openai-community/gpt2", None),
    ("opt-125m", "facebook/opt-125m", None),
    ("pythia-160m", "EleutherAI/pythia-160m", None),
    ("pythia-160m@step1000", "EleutherAI/pythia-160m", "step1000"),
    ("smollm-135m", "HuggingFaceTB/SmolLM-135M", None),
    ("smollm2-135m", "HuggingFaceTB/SmolLM2-135M", None),
]


class HFModel(torch.nn.Module):
    """Gives a Hugging Face causal LM the call signature eval_slm.py expects."""

    def __init__(self, hf_model, max_seq_len: int):
        super().__init__()
        self.m = hf_model
        self.cfg = SimpleNamespace(max_seq_len=max_seq_len)

    def forward(self, ids, mask):
        return self.m(input_ids=ids, attention_mask=mask).logits


class HFTok:
    """Gives a Hugging Face tokenizer the `encode(text).ids` / `token_to_id` interface."""

    def __init__(self, hf_tok, bos_id: int):
        self.t = hf_tok
        self.bos_id = bos_id

    def token_to_id(self, s: str):
        return self.bos_id if s == "<|bos|>" else self.t.convert_tokens_to_ids(s)

    def encode(self, text: str):
        return SimpleNamespace(ids=self.t(text, add_special_tokens=False)["input_ids"])


def wilson(pct: float, n: int, z: float = 1.96):
    p = pct / 100.0
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def score(model, tok, device, limit: int) -> dict:
    out = {}
    for name, fn in (("hellaswag", eval_hellaswag), ("arc_easy", eval_arc_easy), ("piqa", eval_piqa)):
        t0 = time.time()
        r = fn(model, tok, device, limit=limit)
        if "skipped" in r:
            raise RuntimeError(f"{name} skipped: {r['skipped']}")
        r["ci95"] = wilson(r["acc_pct"], r["n"])
        r["sec"] = round(time.time() - t0, 1)
        out[name] = r
        print(f"    {name:9s} {r['acc_pct']:6.2f}%  n={r['n']}  ci95={r['ci95']}  ({r['sec']}s)", flush=True)
    return out


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--full", default="", help="comma list of labels to also score on the full splits")
    ap.add_argument("--only", default="", help="comma list of labels to run (default: all)")
    ap.add_argument("--out", default=str(REPO / "experiments" / "slm_baselines" / "metrics.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    only = {s for s in args.only.split(",") if s}
    full = {s for s in args.full.split(",") if s}
    rows = []
    for label, hf_id, rev in DEFAULT_MODELS:
        if only and label not in only:
            continue
        print(f"=== {label} ({hf_id}{'@' + rev if rev else ''}) ===", flush=True)
        kw = {"revision": rev} if rev else {}
        hf_tok = AutoTokenizer.from_pretrained(hf_id, **kw)
        hf_model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.float32, **kw).to(device).eval()
        bos = hf_tok.bos_token_id if hf_tok.bos_token_id is not None else hf_tok.eos_token_id
        max_len = min(int(getattr(hf_model.config, "max_position_embeddings", 1024) or 1024), 1024)
        model, tok = HFModel(hf_model, max_len), HFTok(hf_tok, bos)
        n_params = sum(p.numel() for p in hf_model.parameters())
        row = {"label": label, "hf_id": hf_id, "revision": rev or "main", "params": n_params,
               "bos_id": bos, "max_seq_len": max_len}
        print(f"  first {args.limit} items:", flush=True)
        row[f"first_{args.limit}"] = score(model, tok, device, args.limit)
        if label in full:
            print("  full splits:", flush=True)
            row["full"] = score(model, tok, device, 10 ** 9)
        rows.append(row)
        del hf_model, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {"rows": []}
    keep = [r for r in prev.get("rows", []) if r["label"] not in {r2["label"] for r2 in rows}]
    result = {
        "harness": "src/slm/eval_slm.py scoring functions (zero-shot, mean log-prob per continuation token, "
                   "first-N items in dataset streaming order)",
        "datasets": {"hellaswag": "Rowan/hellaswag validation", "arc_easy": "allenai/ai2_arc ARC-Easy test",
                     "piqa": "baber/piqa validation"},
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "rows": keep + rows,
    }
    out.write_text(json.dumps(result, indent=2))
    try:
        shown = out.resolve().relative_to(REPO)
    except ValueError:
        shown = out.name
    print(f"Saved -> {shown}")


if __name__ == "__main__":
    main()
