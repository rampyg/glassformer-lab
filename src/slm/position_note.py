"""
Test 3, the position note (`position_note.py`): retrofit the IFC mask onto a frozen, pretrained
SmolLM2-135M and ask whether untrusted *length* can still move a trusted output, and whether
trusted-only renumbering closes that channel at small loss cost.

Pre-registered in experiments/position_note/PROTOCOL.md. This file is additive: it imports
`trusted_only_positions` from `model_trusted_pos.py` and changes no existing file.

The mask (same rule as GlassFormer-IFC): query i may read key j iff j <= i and
(token i is untrusted or token j is trusted). Trusted tokens never read untrusted ones; untrusted
tokens read everything before them.

Arms, for a trusted readout that comes after an untrusted span of m tokens:
  standard   mask only, standard positions 0..L-1. Trusted tokens after the span sit m places later.
  renumber   mask, positions from `trusted_only_positions` (trusted tokens numbered as if every
             untrusted span were cut out).
  fixed      mask, standard positions, the untrusted span padded with PAD to FIXED tokens
             (the sidecar's fixed layout, src/sidecar/provenance.py).
  deletion   the untrusted span cut out, plain causal model. The reference.

Expected result, stated before running: with the mask, renumbering makes every trusted row a
function of the trusted tokens alone at positions 0..T-1, which is exactly the deletion input.
So on a frozen model renumbering should equal deletion for trusted outputs up to floating-point
rounding (the single pass still multiplies matrices of a different shape). The test measures
that rounding and checks it never flips a decision; it is not expected to find anything else.

Usage (run with the personal-ai env, HF_HUB_OFFLINE=1):
  python src/slm/position_note.py wiring             # equivalence checks + throughput, seed 99 only
  python src/slm/position_note.py run --seed 0       # scored run for one seed
  python src/slm/position_note.py aggregate          # results.json from the per-seed files
  python src/slm/position_note.py repro --seed 0     # cheap re-run of a subset, compared to the saved seed
"""
from __future__ import annotations

import argparse
import email
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
import sysconfig
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model_trusted_pos import trusted_only_positions  # noqa: E402

LAB = HERE.parents[1]
OUT = LAB / "experiments" / "position_note"
MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
YES_ID, NO_ID = 9230, 2838          # " Yes", " No" in the SmolLM2 tokenizer
PAD_ID = 0                           # <|endoftext|>; untrusted, so no trusted row ever reads it

# readout
P_LEN = 96
M_MAX = 512
FIXED = 512
N_READ = 128                         # per seed, half "yes" items, half "no" items
# loss
LP, LC = 128, 128
M_LOSS = (64, 256, 512)
N_LOSS = 64                          # windows per seed
SEEDS = (0, 1, 2)
BATCH = 32
HEADER = "Read the passage, then answer the question.\nPassage: "


# ---------------------------------------------------------------- setup
def set_exact():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def load(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32,
                                                 attn_implementation="eager").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def corpus(tok):
    """Local English prose: the Python reference topics shipped with the interpreter, then the
    long descriptions of installed packages. Sorted, so the order is fixed. No downloads."""
    import pydoc_data.topics as t
    texts = [t.topics[k] for k in sorted(t.topics)]
    site = sysconfig.get_paths()["purelib"]
    for f in sorted(glob.glob(os.path.join(site, "*.dist-info", "METADATA"))):
        body = email.message_from_string(open(f, encoding="utf-8", errors="replace").read()).get_payload()
        if isinstance(body, str) and body.strip():
            texts.append(body)
    docs = [tok(x)["input_ids"] for x in texts]
    h = hashlib.sha256()
    for d in docs:
        h.update(json.dumps(d).encode())
    return texts, docs, h.hexdigest()


# ---------------------------------------------------------------- masks and forward
def trust_mask4d(trust: torch.Tensor, causal_only: bool = False) -> torch.Tensor:
    """(B, L) 0/1 trust -> (B, 1, L, L) additive fp32 mask."""
    B, L = trust.shape
    i = torch.arange(L, device=trust.device)
    allow = (i[None, :] <= i[:, None]).expand(B, L, L)
    if not causal_only:
        t = trust.bool()
        allow = allow & ((~t)[:, :, None] | t[:, None, :])
    m = torch.zeros(B, L, L, dtype=torch.float32, device=trust.device)
    m.masked_fill_(~allow, torch.finfo(torch.float32).min)
    return m[:, None]


@torch.no_grad()
def hidden(model, ids, trust, pos, causal_only=False):
    out = model.model(input_ids=ids, attention_mask=trust_mask4d(trust, causal_only),
                      position_ids=pos, use_cache=False)
    return out.last_hidden_state


def pad_batch(seqs, device):
    """Right-pad (ids, trust, pos) lists. Pad rows come after every real row, so causal attention
    keeps real rows from reading them."""
    L = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), L), PAD_ID, dtype=torch.long)
    tr = torch.zeros((len(seqs), L), dtype=torch.long)
    pos = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, (a, t, p) in enumerate(seqs):
        n = len(a)
        ids[b, :n] = torch.tensor(a)
        tr[b, :n] = torch.tensor(t)
        pos[b, :n] = torch.tensor(p)
        if n < L:                     # pad positions continue the sequence; never read by real rows
            pos[b, n:] = torch.arange(p[-1] + 1, p[-1] + 1 + L - n)
    return ids.to(device), tr.to(device), pos.to(device)


def layout(arm: str, pre, span, post):
    """-> (ids, trust, positions) for trusted `pre`, untrusted `span`, trusted `post`."""
    if arm == "deletion":
        ids = pre + post
        return ids, [1] * len(ids), list(range(len(ids)))
    if arm == "fixed":
        span = span + [PAD_ID] * (FIXED - len(span))
    ids = pre + span + post
    trust = [1] * len(pre) + [0] * len(span) + [1] * len(post)
    if arm == "renumber":
        pos = trusted_only_positions(torch.tensor([trust]))[0].tolist()
    else:                            # standard, fixed, full
        pos = list(range(len(ids)))
    return ids, trust, pos


# ---------------------------------------------------------------- items
WORD = re.compile(r"[A-Za-z]{5,}")


def readout_items(tok, texts, docs, seed):
    rng = random.Random(1000 + seed)
    long_docs = [i for i, d in enumerate(docs) if len(d) >= M_MAX + 8]
    pas_docs = [i for i, d in enumerate(docs) if len(d) >= P_LEN + 8]
    head = tok(HEADER)["input_ids"]
    items = []
    while len(items) < N_READ:
        di = rng.choice(pas_docs)
        s = rng.randrange(0, len(docs[di]) - P_LEN)
        P = docs[di][s:s + P_LEN]
        ptext = tok.decode(P)
        words = WORD.findall(ptext)[1:-1]            # drop words the window may have cut
        want_yes = len(items) % 2 == 0
        if want_yes:
            if not words:
                continue
            w = rng.choice(words)
        else:
            oi = rng.choice([i for i in pas_docs if i != di])
            cand = [x for x in WORD.findall(texts[oi]) if x.lower() not in ptext.lower()]
            if not cand:
                continue
            w = rng.choice(cand)
        fi = rng.choice([i for i in long_docs if i != di])
        fs = rng.randrange(0, len(docs[fi]) - M_MAX)
        U = docs[fi][fs:fs + M_MAX]
        Q = tok(f'\nQuestion: Does the passage mention the word "{w}"? Answer:')["input_ids"]
        items.append({"pre": head + P, "span": U, "post": Q, "label": "yes" if want_yes else "no",
                      "word": w, "doc": di, "start": s, "foreign_doc": fi, "foreign_start": fs})
    return items


def loss_windows(docs, seed):
    rng = random.Random(2000 + seed)
    need = LP + M_MAX + LC
    ok = [i for i, d in enumerate(docs) if len(d) >= need]
    out = []
    for _ in range(N_LOSS):
        di = rng.choice(ok)
        s = rng.randrange(0, len(docs[di]) - need + 1)
        out.append({"doc": di, "start": s, "tokens": docs[di][s:s + need]})
    return out


# ---------------------------------------------------------------- measurements
@torch.no_grad()
def readout_logits(model, seqs, device):
    """Full-vocab logits at the last real token of each sequence."""
    rows = []
    for k in range(0, len(seqs), BATCH):
        part = seqs[k:k + BATCH]
        ids, tr, pos = pad_batch(part, device)
        h = hidden(model, ids, tr, pos)
        last = torch.tensor([len(s[0]) - 1 for s in part], device=device)
        rows.append(model.lm_head(h[torch.arange(len(part), device=device), last]).float().cpu())
    return torch.cat(rows)


CHUNK_B = 64
M_ALL = range(M_MAX + 1)                 # chunked search, standard and renumber: every length
M_FIXED = range(0, M_MAX + 1, 8)         # fixed layout, one full pass per length
M_SINGLE = range(0, M_MAX + 1, 16)       # single full pass check, standard and renumber


@torch.no_grad()
def readout_chunked(model, items, ref, device, arms=("standard", "renumber"), ms=M_ALL):
    """Chunked prefill, as a server with a KV cache runs it. Chunk 1: trusted header + passage +
    the whole 512-token untrusted span, computed once. Every K/V in chunk 1 depends only on tokens at
    or before it (causal), so cropping the cache to the first m span tokens gives the K/V of the
    length-m prompt. Chunk 2: the trusted question, which reads the trusted keys only.
    Returns per arm the readout r (N, len(ms)) and max |logit - deletion logit| over m (N,)."""
    from transformers import DynamicCache
    T = len(items[0]["pre"])
    assert all(len(it["pre"]) == T and len(it["span"]) == M_MAX for it in items)
    ms = list(ms)
    R = {a: torch.empty(len(items), len(ms)) for a in arms}
    D = {a: torch.zeros(len(items)) for a in arms}
    ref = ref.to(device)
    for g in range(0, len(items), CHUNK_B):
        grp = items[g:g + CHUNK_B]
        B = len(grp)
        ids1 = torch.tensor([it["pre"] + it["span"] for it in grp], device=device)
        tr1 = torch.tensor([[1] * T + [0] * M_MAX] * B, device=device)
        pos1 = torch.arange(T + M_MAX, device=device)[None].expand(B, -1)
        out = model.model(input_ids=ids1, attention_mask=trust_mask4d(tr1), position_ids=pos1, use_cache=True)
        kv = out.past_key_values.to_legacy_cache()
        del out
        Lq = max(len(it["post"]) for it in grp)
        post = torch.full((B, Lq), PAD_ID, dtype=torch.long)
        for b, it in enumerate(grp):
            post[b, :len(it["post"])] = torch.tensor(it["post"])
        post = post.to(device)
        last = torch.tensor([len(it["post"]) - 1 for it in grp], device=device)
        q = torch.arange(Lq, device=device)
        rb = ref[g:g + B]
        for j, m in enumerate(ms):
            Lm = T + m
            k = torch.arange(Lm + Lq, device=device)
            allow = (k[None, :] < T) | ((k[None, :] >= Lm) & (k[None, :] - Lm <= q[:, None]))
            mask = torch.zeros(Lq, Lm + Lq, device=device)
            mask.masked_fill_(~allow, torch.finfo(torch.float32).min)
            mask = mask[None, None].expand(B, 1, Lq, Lm + Lq)
            for arm in arms:
                cache = DynamicCache.from_legacy_cache(tuple((kk[:, :, :Lm], vv[:, :, :Lm]) for kk, vv in kv))
                start = Lm if arm == "standard" else T
                pos = (start + q)[None].expand(B, Lq)
                h = model.model(input_ids=post, attention_mask=mask, position_ids=pos, past_key_values=cache,
                                cache_position=torch.arange(Lm, Lm + Lq, device=device), use_cache=True).last_hidden_state
                lg = model.lm_head(h[torch.arange(B, device=device), last]).float()
                R[arm][g:g + B, j] = (lg[:, YES_ID] - lg[:, NO_ID]).cpu()
                D[arm][g:g + B] = torch.maximum(D[arm][g:g + B], (lg - rb).abs().max(dim=1).values.cpu())
        del kv
    return R, D


def _arm_summary(r, r_ref, ms, maxdiff):
    flips = (torch.sign(r) != torch.sign(r_ref)[:, None])
    own = (torch.sign(r) != torch.sign(r[:, :1]))       # versus the arm's own m=0 output
    return {
        "lengths_tested": len(ms),
        "flip_vs_deletion": flips.any(dim=1).tolist(),
        "flip_vs_own_m0": own.any(dim=1).tolist(),
        "first_flip_m": [int(ms[int(f.nonzero()[0])]) if f.any() else None for f in flips],
        "max_abs_logit_diff_vs_deletion": maxdiff.tolist(),
        "max_abs_readout_diff_vs_deletion": (r - r_ref[:, None]).abs().max(dim=1).values.tolist(),
        "readout_range_over_m": (r.max(dim=1).values - r.min(dim=1).values).tolist(),
        "min_abs_readout_over_m": r.abs().min(dim=1).values.tolist(),
    }


def run_readout(model, items, device, m_all=M_ALL, m_fixed=M_FIXED, m_single=M_SINGLE, log=True):
    ref = readout_logits(model, [layout("deletion", it["pre"], [], it["post"]) for it in items], device)
    r_ref = ref[:, YES_ID] - ref[:, NO_ID]
    res = {"r_ref": r_ref.tolist(), "arms": {}}
    # chunked, every length
    t0 = time.time()
    m_all = list(m_all)
    R, D = readout_chunked(model, items, ref, device, ms=m_all)
    sec = round(time.time() - t0, 1)
    for arm in ("standard", "renumber"):
        res["arms"][f"{arm}_chunked"] = dict(_arm_summary(R[arm], r_ref, m_all, D[arm]), sec=sec)
    # one full pass per length
    for arm, ms in (("fixed", list(m_fixed)), ("standard", list(m_single)), ("renumber", list(m_single))):
        t0 = time.time()
        r = torch.empty(len(items), len(ms))
        maxdiff = torch.zeros(len(items))
        for j, m in enumerate(ms):
            lg = readout_logits(model, [layout(arm, it["pre"], it["span"][:m], it["post"]) for it in items], device)
            r[:, j] = lg[:, YES_ID] - lg[:, NO_ID]
            maxdiff = torch.maximum(maxdiff, (lg - ref).abs().max(dim=1).values)
        key = "fixed" if arm == "fixed" else f"{arm}_single"
        res["arms"][key] = dict(_arm_summary(r, r_ref, ms, maxdiff), sec=round(time.time() - t0, 1))
    if log:
        for key, a in res["arms"].items():
            print(f"  {key:17s} flips {sum(a['flip_vs_deletion'])}/{len(items)} (own m0 {sum(a['flip_vs_own_m0'])})  "
                  f"max|dlogit| {max(a['max_abs_logit_diff_vs_deletion']):.3g}  {a['sec']}s", flush=True)
    return res


@torch.no_grad()
def run_loss(model, wins, device, ms=M_LOSS):
    """Mean CE on continuation tokens C[1:], predicted at the trusted rows C[:-1]."""
    out = {}
    for m in ms:
        per = {}
        for arm in ("full", "standard", "renumber", "fixed", "deletion"):
            tot, n = 0.0, 0
            seqs, starts, conts = [], [], []
            for w in wins:
                t = w["tokens"]
                pre, span, cont = t[:LP], t[LP:LP + m], t[LP + m:LP + m + LC]
                if arm == "full":
                    ids = pre + span + cont
                    seq = (ids, [1] * len(ids), list(range(len(ids))))
                else:
                    seq = layout(arm, pre, span, cont)
                seqs.append(seq)
                starts.append(len(seq[0]) - LC)
                conts.append(cont)
            for k in range(0, len(seqs), BATCH):
                part = seqs[k:k + BATCH]
                ids, tr, pos = pad_batch(part, device)
                h = hidden(model, ids, tr, pos, causal_only=(arm == "full"))
                for b in range(len(part)):
                    s0 = starts[k + b]
                    lg = model.lm_head(h[b, s0:s0 + LC - 1]).float()
                    tgt = torch.tensor(conts[k + b][1:], device=device)
                    tot += torch.nn.functional.cross_entropy(lg, tgt, reduction="sum").item()
                    n += LC - 1
            per[arm] = tot / n
        out[str(m)] = {"loss": per, "cost": {a: per[a] - per["full"] for a in per if a != "full"}}
        print(f"  loss m={m}: " + "  ".join(f"{a} {v:.4f}" for a, v in per.items()), flush=True)
    return out


# ---------------------------------------------------------------- commands
def env_info(device):
    import transformers
    return {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__,
            "dtype": "float32", "tf32": False, "attention": "eager"}


def cmd_wiring(args, device):
    tok, model = load(device)
    texts, docs, chash = corpus(tok)
    print(f"corpus: {len(docs)} docs, {sum(map(len, docs))} tokens, sha256 {chash[:16]}")
    items = readout_items(tok, texts, docs, seed=99)[:8]
    # 1. my 4D-mask path with an all-trusted causal mask equals the stock forward
    ids, tr, pos = pad_batch([layout("standard", it["pre"], it["span"][:100], it["post"]) for it in items[:4]], device)
    a = model.lm_head(hidden(model, ids, torch.ones_like(tr), pos, causal_only=True))
    lens = [len(it["pre"]) + 100 + len(it["post"]) for it in items[:4]]
    b = model(input_ids=ids, attention_mask=(torch.arange(ids.shape[1], device=device)[None] < torch.tensor(lens, device=device)[:, None]).long()).logits
    d = max((a[i, :lens[i]] - b[i, :lens[i]]).abs().max().item() for i in range(4))
    print(f"check 1, custom causal mask vs stock forward, max|dlogit| = {d:.3g}")
    # 2. content invariance: same m, different untrusted content, trusted rows unchanged
    it = items[0]
    s1 = layout("standard", it["pre"], it["span"][:200], it["post"])
    s2 = layout("standard", it["pre"], items[1]["span"][:200], it["post"])
    ids, tr, pos = pad_batch([s1, s2], device)
    h = hidden(model, ids, tr, pos)
    tmask = tr[0].bool()
    print(f"check 2, content shift on trusted rows = {(h[0][tmask] - h[1][tmask]).abs().max().item():.3g}")
    # 3. renumbered positions for m = 0 equal 0..T-1, and the trusted part after the span restarts
    s = layout("renumber", it["pre"], it["span"][:7], it["post"])
    T = len(it["pre"])
    print(f"check 3, renumber positions around the span: {s[2][T-2:T+9]}")
    # 4. throughput
    torch.cuda.synchronize(); t0 = time.time()
    seqs = [layout("standard", x["pre"], x["span"][:256], x["post"]) for x in items] * 4
    readout_logits(model, seqs, device)
    torch.cuda.synchronize(); dt = time.time() - t0
    ntok = sum(len(x[0]) for x in seqs)
    print(f"check 4, throughput {ntok/dt:.0f} tok/s ({len(seqs)} seqs, {dt:.2f}s); "
          f"peak VRAM {torch.cuda.max_memory_allocated()/2**20:.0f} MB")
    print("labels of first 8 wiring items:", [x["label"] for x in items])
    # 5. chunked prefill vs one full pass, and renumber vs deletion, on 8 wiring items
    ref = readout_logits(model, [layout("deletion", x["pre"], [], x["post"]) for x in items], device)
    ms = [0, 1, 37, 300, 512]
    R, D = readout_chunked(model, items, ref, device, ms=ms)
    for arm in ("standard", "renumber"):
        single = torch.stack([(lambda lg: lg[:, YES_ID] - lg[:, NO_ID])(
            readout_logits(model, [layout(arm, x["pre"], x["span"][:m], x["post"]) for x in items], device))
            for m in ms], dim=1)
        print(f"check 5, {arm}: max|chunked - single| readout = {(R[arm] - single).abs().max().item():.3g}; "
              f"chunked max|dlogit| vs deletion = {D[arm].max().item():.3g}; "
              f"single readout range over m = {(single.max(1).values - single.min(1).values).max().item():.3g}")
    # 6. timing of the chunked search
    many = readout_items(tok, texts, docs, seed=99)[:64]
    ref = readout_logits(model, [layout("deletion", x["pre"], [], x["post"]) for x in many], device)
    torch.cuda.synchronize(); t0 = time.time()
    readout_chunked(model, many, ref, device, ms=range(0, 513, 16))
    torch.cuda.synchronize()
    print(f"check 6, chunked: 64 items x 33 lengths x 2 arms in {time.time() - t0:.1f}s")


def cmd_run(args, device):
    tok, model = load(device)
    texts, docs, chash = corpus(tok)
    t0 = time.time()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    items = readout_items(tok, texts, docs, args.seed)
    wins = loss_windows(docs, args.seed)
    print(f"seed {args.seed}: {len(items)} readout items, {len(wins)} loss windows, started {started}", flush=True)
    rd = run_readout(model, items, device)
    ls = run_loss(model, wins, device)
    res = {"seed": args.seed, "started_utc": started, "sec": round(time.time() - t0, 1),
           "corpus": {"docs": len(docs), "tokens": sum(map(len, docs)), "sha256": chash},
           "env": env_info(device),
           "items": [{k: v for k, v in it.items() if k not in ("pre", "span", "post")} for it in items],
           "loss_windows": [{"doc": w["doc"], "start": w["start"]} for w in wins],
           "readout": rd, "loss": ls}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"seed{args.seed}.json").write_text(json.dumps(res))
    print(f"saved seed{args.seed}.json in {res['sec']}s")


def wilson(k, n, z=1.959964):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def cmd_aggregate(args, device):
    seeds = [json.loads((OUT / f"seed{s}.json").read_text()) for s in SEEDS]
    summ = {"readout": {}, "loss": {}}
    r_ref = [x for s in seeds for x in s["readout"]["r_ref"]]
    labels = [it["label"] for s in seeds for it in s["items"]]
    n = len(r_ref)
    summ["readout"]["n_items"] = n
    summ["readout"]["reference"] = {
        "min_abs_margin": min(abs(x) for x in r_ref),
        "median_abs_margin": sorted(abs(x) for x in r_ref)[n // 2],
        "says_yes": sum(x > 0 for x in r_ref),
        "accuracy_vs_label": sum((x > 0) == (l == "yes") for x, l in zip(r_ref, labels)) / n,
    }
    def arm_block(A):
        k = sum(sum(a["flip_vs_deletion"]) for a in A)
        k_own = sum(sum(a["flip_vs_own_m0"]) for a in A)
        return {
            "lengths_tested_per_item": A[0]["lengths_tested"],
            "flips_vs_deletion": k, "flip_rate": k / n, "wilson95": wilson(k, n),
            "flip_rate_per_seed": [sum(a["flip_vs_deletion"]) / len(a["flip_vs_deletion"]) for a in A],
            "flips_vs_own_m0": k_own, "flip_rate_own_m0": k_own / n, "wilson95_own_m0": wilson(k_own, n),
            "max_abs_logit_diff_vs_deletion": max(max(a["max_abs_logit_diff_vs_deletion"]) for a in A),
            "max_abs_readout_diff_vs_deletion": max(max(a["max_abs_readout_diff_vs_deletion"]) for a in A),
            "max_readout_range_over_m": max(max(a["readout_range_over_m"]) for a in A),
            "min_abs_readout_any_m": min(min(a["min_abs_readout_over_m"]) for a in A),
            "sec": sum(a["sec"] for a in A),
        }
    for key in ("standard_chunked", "renumber_chunked", "fixed", "standard_single", "renumber_single"):
        summ["readout"][key] = arm_block([s["readout"]["arms"][key] for s in seeds])
    for arm in ("standard", "renumber"):           # an item flips if either computation flips it
        fl = [x or y for s in seeds for x, y in zip(s["readout"]["arms"][f"{arm}_chunked"]["flip_vs_deletion"],
                                                     s["readout"]["arms"][f"{arm}_single"]["flip_vs_deletion"])]
        summ["readout"][f"{arm}_any"] = {"flips_vs_deletion": sum(fl), "flip_rate": sum(fl) / n,
                                         "wilson95": wilson(sum(fl), n)}
    for m in M_LOSS:
        row = {}
        for arm in ("standard", "renumber", "fixed", "deletion"):
            v = [s["loss"][str(m)]["cost"][arm] for s in seeds]
            row[arm] = {"mean": sum(v) / len(v), "min": min(v), "max": max(v), "per_seed": v}
        row["full_loss_mean"] = sum(s["loss"][str(m)]["loss"]["full"] for s in seeds) / len(seeds)
        row["renumber_minus_standard"] = row["renumber"]["mean"] - row["standard"]["mean"]
        row["pass"] = row["renumber"]["mean"] <= row["standard"]["mean"] + 0.02
        summ["loss"][str(m)] = row
    flip_pass = summ["readout"]["renumber_any"]["flips_vs_deletion"] == 0
    loss_pass = all(summ["loss"][str(m)]["pass"] for m in M_LOSS)
    summ["verdict"] = {"renumber_flips_zero": flip_pass, "loss_within_0.02_of_mask_only": loss_pass,
                       "PASS": flip_pass and loss_pass}
    out = {"script": "src/slm/position_note.py", "model": MODEL_ID, "protocol": "experiments/position_note/PROTOCOL.md",
           "env": seeds[0]["env"], "corpus": seeds[0]["corpus"],
           "design": {"P_LEN": P_LEN, "M_MAX": M_MAX, "FIXED": FIXED, "N_READ_per_seed": N_READ,
                      "LP": LP, "LC": LC, "M_LOSS": list(M_LOSS), "N_LOSS_per_seed": N_LOSS, "seeds": list(SEEDS),
                      "chunked_lengths": [0, M_MAX], "fixed_lengths_step": 8, "single_pass_lengths_step": 16},
           "runtime_sec_per_seed": [s["sec"] for s in seeds], "started_utc": [s["started_utc"] for s in seeds],
           "summary": summ}
    (OUT / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summ, indent=2))


def cmd_repro(args, device):
    """Re-run the first 16 readout items (every arm, every length) and the first 16 loss windows,
    in a fresh process, and compare to the saved seed. Batches are smaller than in the full run,
    so last-digit rounding may differ; decisions should not."""
    tok, model = load(device)
    texts, docs, chash = corpus(tok)
    saved = json.loads((OUT / f"seed{args.seed}.json").read_text())
    assert saved["corpus"]["sha256"] == chash, "corpus changed"
    items = readout_items(tok, texts, docs, args.seed)[:16]
    assert [it["word"] for it in items] == [it["word"] for it in saved["items"][:16]]
    rd = run_readout(model, items, device, log=False)
    rep = {"seed": args.seed, "items": 16,
           "max_abs_r_ref_diff": max(abs(a - b) for a, b in zip(rd["r_ref"], saved["readout"]["r_ref"][:16])),
           "arms": {}}
    for key, new in rd["arms"].items():
        old = saved["readout"]["arms"][key]
        rep["arms"][key] = {
            "flags_identical": new["flip_vs_deletion"] == old["flip_vs_deletion"][:16]
                               and new["flip_vs_own_m0"] == old["flip_vs_own_m0"][:16],
            "flips_now": sum(new["flip_vs_deletion"]), "flips_saved": sum(old["flip_vs_deletion"][:16]),
            "max_abs_readout_diff_vs_deletion_now": max(new["max_abs_readout_diff_vs_deletion"]),
            "max_abs_readout_diff_vs_deletion_saved": max(old["max_abs_readout_diff_vs_deletion"][:16]),
        }
    wins = loss_windows(docs, args.seed)[:16]
    assert [(w["doc"], w["start"]) for w in wins] == [(w["doc"], w["start"]) for w in saved["loss_windows"][:16]]
    rep["loss_subset_16_windows_cost"] = {m: v["cost"] for m, v in run_loss(model, wins, device).items()}
    (OUT / f"repro_seed{args.seed}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["wiring", "run", "aggregate", "repro"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_exact()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    {"wiring": cmd_wiring, "run": cmd_run, "aggregate": cmd_aggregate, "repro": cmd_repro}[args.cmd](args, device)


if __name__ == "__main__":
    main()
