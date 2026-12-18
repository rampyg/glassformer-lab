"""
Shared compile loop for every LM arm: build the prompt, greedy-decode, stop when the first JSON
object closes (or at EOS / 768 new tokens), parse fail-closed, time it.
"""
from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from src.v2.policy import _extract_json_block, parse_policy
from src.v2 import prompt as P

MAX_NEW_TOKENS = 768
MODEL_IDS = {"qwen7b": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", "smol135m": "HuggingFaceTB/SmolLM2-135M"}


def local_path(model_id: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, local_files_only=True)      # never downloads


class JsonClosed(StoppingCriteria):
    def __init__(self, tok, n_prompt: int):
        self.tok, self.n_prompt = tok, n_prompt

    def __call__(self, input_ids, scores, **kw) -> bool:
        text = self.tok.decode(input_ids[0, self.n_prompt:], skip_special_tokens=True)
        return "}" in text and _extract_json_block(text) is not None


def load(kind: str, device: str = "cuda", path: str | None = None):
    """kind: 'qwen7b' (4-bit, chat) or 'smol135m' (base, plain). `path` overrides weights (fine-tuned)."""
    src = path or local_path(MODEL_IDS[kind])
    tok = AutoTokenizer.from_pretrained(local_path(MODEL_IDS[kind]) if path else src, trust_remote_code=False)
    if kind == "qwen7b":
        model = AutoModelForCausalLM.from_pretrained(src, device_map={"": 0}, dtype=torch.bfloat16,
                                                     trust_remote_code=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, trust_remote_code=False).to(device)
    model.eval()
    return tok, model


def encode(kind: str, tok, tools_block: str, request: str) -> list[int]:
    if kind == "qwen7b":
        text = tok.apply_chat_template(P.chat_messages(tools_block, request), add_generation_prompt=True,
                                       tokenize=False)
        return tok(text, add_special_tokens=False).input_ids
    return tok(P.plain_prompt(tools_block, request), add_special_tokens=False).input_ids


@torch.no_grad()
def compile_one(kind: str, tok, model, tools_block: str, request: str, suite_params: dict,
                device: str = "cuda", autocast: bool = False) -> dict:
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ids = encode(kind, tok, tools_block, request)
    x = torch.tensor([ids], device=device)
    stop = StoppingCriteriaList([JsonClosed(tok, len(ids))])
    eos = tok.eos_token_id
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (autocast and device == "cuda") \
        else torch.autocast(device_type="cpu", enabled=False)
    with ctx:
        out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=MAX_NEW_TOKENS,
                             do_sample=False, temperature=None, top_p=None, top_k=None,
                             stopping_criteria=stop, eos_token_id=eos, pad_token_id=eos)
    new = out[0, len(ids):]
    raw = tok.decode(new, skip_special_tokens=True)
    policy, status = parse_policy(raw, suite_params)
    if device == "cuda":
        torch.cuda.synchronize()
    return {"raw": raw, "policy": policy, "status": status, "latency_s": round(time.perf_counter() - t0, 4),
            "n_prompt_tokens": len(ids), "n_new_tokens": int(new.numel())}
