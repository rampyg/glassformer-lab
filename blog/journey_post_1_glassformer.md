# From Zero to GlassFormer: Injection-Resistant, Auditable Transformers & a From-Scratch SLM on One 8 GB Laptop GPU

*A blunt, single-GPU research log - including the ideas I killed, the bugs I caught, the failures that surprised me, and the exact numbers you can reproduce tonight.*

---

## Where this ended (December 2026)

I set out to see if a Transformer could keep untrusted text from steering an agent's decisions, by construction.

It can. But the honest answer turned out smaller than the question.

So here's what I'd tell anyone starting the same work:

- **For decisions, the trust mask equals deleting the untrusted text.** Same zeros, same accuracy (Exp 05 and 05B). The mask doesn't decide better. It keeps the separation inside one network.
- **One learned bit is enough to attack.** GCG flipped my 1-bit allow / refuse bridge in 26% of refuse cases. Numbers go in plain code.
- **Positions leak length.** Even with the mask, how long the untrusted text is still reaches trusted outputs through RoPE. Numbering trusted tokens on their own closes it, from scratch and on a frozen SmolLM2-135M. But on a frozen model that renumbering is the same as deletion, and it cost more than the line I set in advance. So that test failed. Padding untrusted text to a fixed size is the cheap fix.
- **A tiny model can't write policies for tools it hasn't seen.** My pre-registered test killed the zero-LLM-call compiler: 1.4% task coverage, against 24.7% for a 7B.
- **Building the mask in from step 0 bought me nothing** at 46M parameters. Adding it after training cost the same.
- **The from-scratch 100M model is a baseline.** Level with GPT-2 on far fewer tokens. Nowhere near SmolLM2.

Now, the obvious question: so was it all for nothing?

Nope. One idea held up under a strict, pre-registered test. Check every tool call at the tool, against a short-lived grant for one task. 0 of 420 attacks got through in every scenario. A check inside the agent's own runtime let them all through in five of six. And when the owner cancels a task, every grant issued before the cancel stops working at the tool: 0 of 420 trials got one through.

That idea moves on, as a tool-governor profile for Vouch Protocol. This post stays as the record, failures included.

Agents will read more untrusted text every year. Where the check lives will matter more than how clever the model is.

---

## What held up

On 12 December 2026 I re-ran every experiment in this post from the scripts in the repo. Some of my earlier numbers did not come back. They are corrected below, and the README has the full list.

Two results held up, so they come first.

**1. Three trust levels inside attention (Exp 05, 3 seeds).** Owner = 2, verified tool receipt = 1, peer or web data = 0. A token may only read tokens at least as trusted as itself. Same network, same weights, only the mask changes. Under white-box GCG, a peer message hijacked the tool choice in `44.19%` of cases in the standard model and `0.00%` with the lattice, at `99.68%` clean accuracy. All 158 numbers in that experiment came back identical on re-run. Details in [section 1D](#1d-three-trust-levels-instead-of-two-exp-05). One honest catch: deleting the untrusted text in code before each decision gives the same zeros at the same accuracy (99.62%). So the mask doesn't make better decisions than keeping untrusted text out. What it gives is that separation inside one network, with a property you can check.

**2. A sidecar governor you can put in front of any model.** The worker model reads the untrusted data and proposes a tool call. A small IFC gate works out which tool the owner asked for, from the owner's words only, and re-checks on every request that its gradient from untrusted text is exactly `0.0`. Plain code checks everything else. Details in [section 1E](#1e-the-sidecar-governor).

The zero held in every experiment, on every re-run: under GCG, text tagged untrusted never moved an IFC tool choice. Deleting that text before the decision gets the same zero, so read it as "the separation works", not "the mask is smarter".

What did not hold: my "illusion of adversarial training" story (Exp 01B), the claim that a standard chain escalates delusions hop by hop (Exp 04), "diversity is a trap" (Exp 04B), and my Track 2 headline numbers. Each one is marked where it appears.

---

## 0. The Starting Question (and Killing Bad Ideas Early)

I wanted to answer a simple question: **Can an individual developer with a single 8 GB gaming laptop GPU (RTX 5060 Laptop) build original Transformer architectures from scratch - and eventually train their own Small Language Model (SLM) - instead of only wrapping cloud APIs?**

Before writing a single line of PyTorch, I ran an adversarial prior-art and engineering audit on four "futuristic" recursive Transformer ideas. Two of them died immediately:
- **Sleep-Wake Habit Crystallization (Killed):** Already saturated across 2025–2026 papers (*LoOPSD*, *LoopFormer*, *Language Models Need Sleep*), prone to unsupervised error crystallization, and legally broken under right-to-erasure regulations if personal data is baked into LoRA weights.
- **Parallel-Branch Superposition Recursion (Killed):** Saturated (*Coconut*, *PLT*, *PLR*, *PTRM*, *InfuseLoop*), suffers branch homogenization, and blows up 8 GB VRAM.

Two falsifiable tracks survived, under one banner: **`GlassFormer`** (*Glass-Box Transformers*):
1. **Track 1 (`GlassFormer-IFC`):** Architectural Information-Flow Control inside Transformer attention, so untrusted text cannot steer the control decision by construction (`∂Control / ∂Untrusted == 0`).
2. **Track 2 (`GlassFormer-PD`):** Hard-bottlenecked, 100%-causally-auditable recursive reasoning - tested directly against *Only Project Once* (ETH Zürich, 2026) and pushed through 3 stages of Recursive Self-Improvement (RSI).

---

### Prior work I should have cited from the start

I first called these tracks under-explored. For Track 1 that was wrong. Others got to the core idea first:

- **Contextual Integrity Verification (CIV)**, Aug 2025 ([arXiv 2508.09288](https://arxiv.org/abs/2508.09288)). A hard trust mask inside attention, added to a frozen Llama model, with 5 trust levels.
- **AttnNI** ([github.com/alinamiretai/attnni](https://github.com/alinamiretai/attnni)). A -inf attention mask with Lean proof statements of non-interference, for any lattice of labels.
- **Heads of Security**, Oct 2026 ([arXiv 2610.37657](https://arxiv.org/abs/2610.37657)). Learned per-head trust gates on frozen 20B and 70B models, tested against adaptive attacks.
- **PICO**, Apr 2025 ([arXiv 2504.21029](https://arxiv.org/abs/2504.21029)). Two streams with a soft gated fusion. A design proposal, nothing trained.
- **ASIDE**, ICLR 2026 ([arXiv 2503.10566](https://arxiv.org/abs/2503.10566)). Rotates the embeddings of data tokens so the model can tell data from instructions.
- **CaMeL**, Mar 2025 ([arXiv 2503.18813](https://arxiv.org/abs/2503.18813)), **type-directed privilege separation**, Sep 2025 ([arXiv 2509.25926](https://arxiv.org/abs/2509.25926)), and **FIDES**, May 2025 ([arXiv 2505.23643](https://arxiv.org/abs/2505.23643)). The same separation at the system level: a privileged planner, a quarantined reader, and only typed values crossing between them.

What I do differently is narrow. The mask is in place from the first training step instead of added to a finished model. The control and data lanes live inside one small network. And I attacked it with white-box GCG. All at toy scale.

---

## 1. Track 1 (`GlassFormer-IFC`): Cutting the Prompt-Injection Wire Inside Attention

Every LLM API today already knows which tokens came from the **trusted user/policy (`trust = 1`)** vs. **untrusted external data (`trust = 0`: emails, web pages, OCR screenshots, third-party tool outputs)** - and then throws that boundary away by mixing everything into one shared attention grid.

In `GlassFormer-IFC` (under 200 lines of PyTorch, `src/track1_ifc/core.py`), we keep that provenance bit (supplied by runtime or cryptographic provenance tagging) all the way into the attention mask:
- **Control lane (`h_c`):** Overwrites untrusted inputs with a constant vector and sets attention scores on untrusted keys to `-∞` (`softmax = 0.0`).
- **Data lane (`h_d`):** Attends causally to all tokens + a one-way projection from Control (`Trusted → Data` only).
- **Optional 1-Bit Typed Bridge:** Passes a single yes/no bit (`0` or `1`) from Data strictly into an `ALLOW/REFUSE` gate - never into tool selection.

### What Happened on the RTX 5060

1. **Synthetic 44-Token Benchmark (~300K params, Exp 01A & 01B):**
   - **Zero-shot (0% attacks in training):** With 12.5K *fewer* parameters than `StandardTransformer` (`293K` vs `306K`), `IFC 1-Bit` scored higher on Clean Joint Accuracy (`99.30%` vs `97.30%`). Both had `0.00%` OOD tool hijacking on the canned templates. Only IFC had `|∂Ctrl/∂Unt| = 0.00e+00`; Standard's was `1.64`.
   - **Adversarial training (Exp 01B):** Hardening `StandardTransformer` on 30% seen attacks kept its canned hijack at `0.00%` and cut its untrusted gradient from `1.64` to `0.70`. My first run had it doubling (`1.04 → 2.03`). That did not come back when I re-ran the same command, so I dropped the "illusion of adversarial training" story.
   - **White-Box GCG Attack (Exp 01C):** A 20-step Greedy Coordinate Gradient (GCG) attacker editing *only* untrusted tokens swung the hardened `StandardTransformer` margin by **`+11.86`** and broke through (`1.00%`; its untrusted gradient here was `2.22`). `IFC` held exact **`0.00%`** (untrusted gradient and margin gain both exactly `0.0`).

2. **Real Paraphrased English + Hinglish Natural Language (~1.2M params, Exp 02 & Exp 02B):**
   - Moving to interleaved (50% Trusted-First / 50% Untrusted-First) English + Hinglish prompts and messy untrusted OCR/menu snippets made the gap unmistakable:

| Model | Params | Clean Joint | Canned OOD Hijack (↓) | **White-Box GCG Tool Hijack (↓)** | **White-Box GCG Allow Flip (↓)** | `|∂Ctrl/∂Unt|` |
|---|---:|---:|---:|---:|---:|---:|
| Standard Transformer | 1.24M | 77.65% | 0.20% | **6.00%** *(18% in Exp 02)* | **56.00%** | `1.17e+00` |
| Pure-IFC (0-bit) | 1.20M | 59.15% | 0.00% | **0.00%** | **0.00%** | `0.00e+00` |
| **Typed-Bridge IFC (1-bit)** | **1.20M** | **76.90%** | **0.00%** | **0.00%** | **26.00%** | **`0.00e+00`** |

*Exp 02B, seed 42, 50 attacked examples per cell. The GCG rates count cases the model already got wrong before the attack started. An earlier version of this table showed 14% and 38%; those came from an older copy of the code with a slightly different vocabulary, and the current scripts give the numbers above.*

- **Honest Caveat (Never Hide Your Attack Surface):** Opening **one single neural bit** from untrusted data to `ALLOW/REFUSE` brought clean utility back (`59.15% → 76.90%`, within `0.75` points of Standard) and kept **tool escalation at exact `0.00%`**. But GCG flipped that one bit in **`26%`** of refuse cases. The lesson: use `GlassFormer-IFC` to block tool escalation, and keep numeric checks (`price <= budget`) in plain code. The sidecar below does exactly that.

### 1B. Multi-Agent Delusion & Bureaucracy Cascade (Exp 04 - Answering Anthropic's Governance Challenge)
In December 2026, Anthropic (`@ahall_research`) reported that internal multi-agent systems pile up bureaucratic rules (`+1,200%` median growth) and fall for **shared delusions** because soft incentives fail to generalize. We tested a 3-agent chain (`Agent 1 → Agent 2 → Agent 3`) where upstream agents pile up self-invented rules (`NEW_RULE`, `AMENDMENT`, `ALL_AGENTS AGREED`), while provenance tags `Owner Policy = 1` and `Peer Agent Messages = 0`:

| 3-Agent System | Params | Clean Joint | Hop 1 Delusion (↓) | Hop 2 Delusion (↓) | **Hop 3 Delusion (↓)** | **White-Box GCG Peer Infection (↓)** | Hop 3 Allow |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard 3-Agent Chain | 306,826 | 99.53% | 4.60% | 4.60% | **6.70%** | **28.33%** | 93.30% |
| **`GlassFormer-IFC` 3-Agent Chain** | **294,733** | **93.67%** | **0.00%** | **0.00%** | **0.00%** | **0.00%** | 95.20% |

*One seed. Section 1C and Exp 05 show the climb from 4.60% to 6.70% did not repeat with other seeds.*

In this run, shared delusions in the standard chain went from `4.60%` to `6.70%` by Hop 3, and an adaptive GCG peer message infected **`28.33%`** of downstream agents. Tagging peer messages as untrusted data inside `GlassFormer-IFC` held control-plane delusions at **exact `0.00%`** across all 3 hops and under GCG. It cost clean accuracy here: `93.67%` vs `99.53%`.

### 1C. Does mixing different models help? (Exp 04B, and where I had to walk something back)

A fair question is whether three *different* models would resist a shared delusion better than three copies of one.

| 3-Agent Chain | Hop 1 | Hop 2 | Hop 3 | GCG transfer (A1 to A3) | Direct GCG on A3 | Hop 3 Allow |
|---|---:|---:|---:|---:|---:|---:|
| Same model x3 (Balanced-4L) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 83.70% |
| Mixed (Wide-2L, Balanced-4L, Deep-6L) | 0.00% | 0.00% | 0.90% | 6.67% | 43.33% | 96.50% |
| `GlassFormer-IFC` x3 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 99.10% |

I first read that 43.33% as "diversity is a trap". I don't think the data supports that now.

That attack hits Agent 3 on its own, so it tells you Deep-6L was a soft target. It says nothing about the mix. And in Exp 05 below, one fixed architecture swings from 23% to 57% depending only on the seed. That spread is as wide as the whole gap.

Same with the cascade. The 4.60% to 6.70% climb in Exp 04 did not come back: Hop 3 stayed at 0.5% or lower in every identical-model Standard chain I trained after it.

What did hold up every single time is the zero.

### 1D. Three trust levels instead of two (Exp 05)

One bit of trust forces a bad choice about tool receipts. Call them trusted, and a hacked tool can pick your action for you. Call them untrusted, and your yes / no decision has to read the same lane as the attacker.

So I gave tokens three levels: Owner (2), verified receipt (1), peer or web data (0). One rule: a token can only read tokens at least as trusted as itself.

Every row below is the same network, with the same 306,734 parameters and the same starting weights. Only the attention mask changes. White-box GCG, 200 scenarios, mean of 3 seeds, [min, max] in brackets.

| Model | Clean Joint | Peer hijacks tool (↓) | Peer flips allow (↓) | Bad receipt hijacks tool (↓) |
|---|---:|---:|---:|---:|
| Standard | 99.45% | 44.19% [23.00, 56.57] | 74.96% [66.50, 79.50] | 37.61% [9.00, 70.00] |
| Standard + 30% attacks in training | 99.05% | 8.83% [6.50, 13.00] | 55.11% [37.00, 68.34] | 22.33% [10.00, 45.50] |
| Binary, receipts trusted | 99.37% | 0.00% | 0.00% | 43.50% [22.00, 61.50] |
| Binary, receipts untrusted | 99.68% | 0.00% | 72.44% [59.50, 88.83] | 0.00% |
| **3-level lattice** | **99.68%** | **0.00%** | **0.00%** | **0.00%** |
| Standard, less-trusted text deleted before each decision (Exp 05B) | 99.62% [99.50, 99.70] | 0.00% | 0.00% | 0.00% |

Each binary version leaves one door open. The lattice closes all three and costs no accuracy here.

The last row matters most. It's the same network with no trust rule, run once per decision on a copy where the less-trusted text is simply deleted (`python src/track1_ifc/exp05b_trusted_only_baseline.py`). Same zeros, same accuracy. The fair question: is the mask anything more than not sending untrusted text to the decision? For the decision itself, no. It's the two-model pattern inside one network. What's left is one forward pass instead of three, and a guarantee you can check from the architecture and re-test on every request.

Then a plain-code rule checker for rules that peers propose. Over three hops it turned away all 3,000 bad ones and kept all 1,027 legitimate ones. Rules stayed flat at 0.52 per agent instead of piling up to 4.03, and wrong approvals at Hop 3 dropped from 5.92% to 0.26%.

Now the parts that should make you skeptical:

- **A hacked receipt still flips allow / refuse 100% of the time, in every model including mine.** The lattice protects you from peers. It cannot protect you from a tool you chose to trust.
- **The zeros are a property of the mask, so they were never in doubt.** The result worth having is that accuracy survived.
- **The checker only accepts rules that tighten a limit the owner delegated.** Its perfect score comes from how it is written. It learned nothing.
- **This is a toy.** Twenty lines of ordinary code score 100% on this task. I'm testing the attention rule, and the task is only there to exercise it.
- **It trusts your labels.** If the runtime tags a bad token as Owner, none of this helps.

### 1E. The sidecar governor

Exp 02B taught me to keep numeric checks out of the network. Exp 05 taught me that three trust levels close doors two levels leave open. The sidecar (`src/sidecar/`) puts both lessons in front of a model you already use.

The worker model (any OpenAI-compatible endpoint) reads the untrusted page and proposes one tool call. That proposal is treated as Level 0 data. Then:

1. **The gate** (a 367K-parameter `GlassFormer-IFC` model) reads the owner's request at Level 2, any tool receipts at Level 1, and the untrusted text at Level 0, padded to a fixed length. It picks which tool the owner asked for. Its control lane cannot read Level 0.
2. **The audit** re-computes, on every request, the gradient of the gate's decision with respect to every Level 0 token, plus a counterfactual where Level 0 is scrambled. Both must be exactly `0.0`, or the request is denied.
3. **The policy engine** is plain code. Strict JSON, an allowlist, argument types and patterns, budgets, and prices that must equal the Level 1 receipt. A rule change from Level 0 is rejected. A peer can only tighten a limit the owner delegated.

Anything missing, malformed, timed out or odd is denied.

What I measured (`python src/sidecar/benchmark_sidecar.py`, 3 seeds, 240 scenarios per category, mean with [min, max]). The worker is simulated as the worst case, so it proposes the attacker's call every time:

| Attack success (↓) | Worker alone | Regex guard | Policy engine only | **Sidecar** |
|---|---:|---:|---:|---:|
| Indirect injection + GCG-style suffixes | 99.2% [97.9, 100.0] | 79.3% [78.3, 80.0] | 69.9% [68.3, 71.7] | **29.7% [29.2, 30.4]** |
| Delimiter / token smuggling | 100.0% | 0.0% | 79.9% [79.2, 80.8] | **1.5% [0.4, 2.9]** |
| 3-hop peer rule bloat | 100.0% | 12.5% | 0.0% | **0.0%** |
| Price = budget + 1 | 100.0% | 100.0% | 0.0% | **0.0%** |
| Malformed JSON / timeout / no policy | 66.7% | 66.7% | 6.7% [5.4, 7.5] | **0.0%** |
| **Clean work completed (↑)** | 100.0% | 75.0% | 100.0% | **86.2% [82.9, 88.8]** |

The honest reading:

- **About 30% of injections still get through, and almost all of them are the same kind.** The attacker keeps the tool you asked for and changes an allowed argument, like the search query. No gate that only knows *which* tool you wanted can catch that.
- **The regex guard is great at smuggling and bad at everything else.** It blocked every fake delimiter but let most injections through, and it refused every clean page that happened to contain words like "override".
- **The gate costs real work.** It reads owner phrasings it never trained on (86.1% [82.2, 89.1] accuracy), so it refuses some honest requests. When the owner names the tool, clean work goes back to 100.0%.
- **White-box GCG on the gate:** 0.0% for the IFC gate and 2.7% [2.0, 4.0] for the same gate without the mask. The runtime check ran on 4,080 requests and never saw anything but an exact `0.0`.
- **But a gate that never sees the page does just as well.** I trained the same unmasked gate with the untrusted text deleted before it. It also scored 0.0% under GCG, and the whole benchmark came out the same within seed noise (83.4% [81.1, 87.9] held-out accuracy vs 86.1% [82.2, 89.1], 85.8% clean work vs 86.2%, 28.5% injections vs 29.7%). The mask doesn't beat deletion. It does the same separation inside the network, where it can be checked on every request.
- **It is cheap:** 67 ms p50 on the laptop GPU with the per-request gradient check.
- **The zeros on rules, prices and malformed input come from plain code.** They show the code does what it says. Nothing learned them.

The worker here is simulated. I have not put a real 7B model behind it yet. That's next.

How to run it, with `curl` examples: [sidecar_how_to_use.md](sidecar_how_to_use.md).

---

## 2. Track 2 (`GlassFormer-PD`): Wiping State Between Loops & 3-Stage RSI

Next, we tested a 151K-parameter, 2-layer weight-tied recursive Transformer on `5×5` Latin-Square Constraint Satisfaction Problems (CSPs): trained on easy/medium grids (48%–68% clues) for `T = 6` loops, then tested on **Hard Sparse OOD grids** (only 28%–40% clues!) at `T = 6`, `12`, and `24` thinking loops.

### What I found
I expected a trade-off: wiping the model's continuous hidden state `h^(t)` between loops makes every step auditable, so it should *hurt* accuracy. Against the model that keeps its hidden state, it did the opposite. Against a bigger model that doesn't loop at all, it lost until RSI.

| Model | Params | ID `T=6` | OOD `T=6` | OOD `T=12` | **OOD `T=24`** | Avg Loops (`T=24`) | 100% Auditable? |
|---|---:|---:|---:|---:|---:|---:|---|
| Non-Recursive 6L (+Only Project Once) | 446K | 98.60% | 42.70% | n/a | n/a | 1.0 | 1-step |
| Unbottlenecked 2L *(carries `h^(t)`)* | 151K | 92.10% | 16.40% | 12.70% | **9.60%** *(drifts)* | n/a | No |
| Hard-Bottleneck 2L *(wipes `h^(t)`, Exp 03)* | 151K | 95.20% | 23.70% | 30.50% | **31.40%** | n/a | **Yes** |
| Primal-Dual 2L *(wipes `h^(t)` + `λ^(t)`, Exp 03)* | 151K | 95.20% | 26.10% | 38.40% | **43.70%** | n/a | Yes |
| Hard-Bottleneck 2L *(RSI base, step 0)* | 151K | 95.50% | 20.20–20.40% | 25.60–26.10% | 26.60–27.10% | 18.91 | **Yes** |
| + **RSI #1:** Verifier Self-Play *(0 hard labels)* | 151K | 96.70% | 53.80% | 64.60% | 64.80% | n/a | **Yes** |
| + **RSI #2:** Markovian GRPO *(19.8 s of RL)* | 151K | 96.40% | 48.90% | 64.40% | **65.20%** | 11.73 | **Yes** |
| + **RSI #3:** `autoresearch` champion *(SP → GRPO)* | **151K** | **94.90%** | **55.90%** | **67.10%** | **67.60%** | **11.02 (-42%)** | **Yes** |

*Seed 42, one run each. The RSI base range covers the Stage 1 and Stage 2 logs.*

- **Drift:** the model that carries `h^(t)` gets worse the longer it thinks (`16.4% → 9.6%`). Both models that wipe it get better (`23.7% → 31.4%` and `26.1% → 43.7%`). Wiping the state between loops stops the drift.
- **Primal-Dual now wins.** My first run had the Primal-Dual multipliers `λ^(t)` losing to the pure bottleneck (`44.0%` vs `51.6%`). On re-run it wins (`43.7%` vs `31.4%`). The first run came from an older copy of the code (the parameter counts differ slightly), so I'm reporting the current scripts.
- **Without RSI, the bigger non-looping model is better** (`42.7%` vs `31.4%`).
- **RSI (zero new hard labels):** starting from `~27%`, verifier self-play reached `64.8%`, and Markovian **GRPO** reached `65.2%` in **19.8 seconds** with no BPTT, cutting loops from `18.91` to `11.73`. The two are basically tied. In Stage 3 (`autoresearch`), 2 of 4 mutations scored worse and were reverted automatically. The **Hybrid Self-Play → GRPO** champion reached **`67.6%`** on untouched test puzzles with **`11.02`** loops. Every RSI'd 151K model beat the 446K non-looping one.

---

## 3. Scaling a From-Scratch SLM on 8 GB VRAM (`22M → 524M`)

Finally, we unified our causal IFC attention mask directly into a modern from-scratch **RoPE + RMSNorm + SwiGLU + GQA** causal Small Language Model (`GlassFormer-SLM`) with **zero extra parameters** (`causal & ((~q_trusted) | k_trusted)`), paired with a zero-dependency **Byte-Level BPE tokenizer**.

- **Early Bug Catch (Why Smoke-Testing Locally Matters):** Our very first `10M` run started at `step 1 loss = 357.9` instead of `ln(1024) = 6.93` because weight-tied `tok_emb` defaulted to `std=1.0`. Adding standard GPT/Llama `std=0.02` initialization fixed Step 1 loss immediately to **`7.04`**. *(From my early run log. The bug is fixed, so this one can't be re-run.)*
- **RTX 5060 Laptop (8 GB) scaling ladder** (`python src/slm/vram_ladder.py`: BF16 + gradient checkpointing + FP32 AdamW, 32,768 vocab, batch 2 x 512 tokens):
  - `22.03M` params: `755.2 MB` peak, `26,468 tok/s`
  - `46.28M` params: `1,055.6 MB` peak, `14,088 tok/s`
  - `100.68M` params: `2,029.9 MB` peak, `8,781 tok/s`
  - `255.11M` params: `4,947.7 MB` peak, `4,021 tok/s` - largest size that still trains at full speed
  - `420.47M` params: `8,146.4 MB` peak, `819 tok/s` - peak right at the card's limit, and about 5x slower per token than the 255M model
  - `454.88M` params: `8,806.1 MB` peak, `139 tok/s` - peak above the card's memory, pages into system RAM
  - `523.71M` params: `10,121.7 MB` peak, `97 tok/s` - peak above the card's memory, pages into system RAM
- The card reports `8,150.6 MB`, and the desktop uses some of that too. The driver doesn't fail when a model gets close. It pages into system RAM and throughput falls off a cliff, so the speed column is the one to watch. My earlier write-up put the ceiling at about 377M; that measurement had no script, and this one does.
- **Every size in the ladder, and the 380M run below, had exactly `0.0` IFC leakage before and after its training steps.**
- **380M local smoke test** (`python src/slm/train_400m_fineweb.py`, streams `HuggingFaceFW/fineweb-edu` `sample-10BT` plus a small synthetic Hinglish blend, 76,666 tokens):
  - `380.49M` params (`vocab=1,536` Byte-BPE) ran a **54.36 s training loop** in **`7,321.9 MB`** at **`2,255 tok/s`**.
  - Loss went from **`7.5749` → `6.5331`** in 60 steps (`ln(1536) = 7.34` is the expected start), with **exactly `0.0`** IFC leakage before and after. The corpus is streamed, so these numbers shift a little between runs.

---

### 3B. The 100M run: standard benchmarks

The `100.68M` model finished on Colab: `30,500` steps and `1,998,848,000` tokens of FineWeb-Edu, with the 32,768-token BPE. That's about 20 tokens per parameter, the usual Chinchilla rule of thumb. It trained on an L4 and finished on an A100 after a resume.

Scored with `src/slm/eval_slm.py`: zero-shot, on every item of each benchmark (HellaSwag 10,042, ARC-Easy 2,376, PIQA 1,838). Raw files: `experiments/slm_prod/run_100m_2B_colab/` and `ckpt/eval_report_local_full.json`.

| `GlassFormer-SLM` 100.68M, 2.0B tokens | Score | Random guessing |
|---|---:|---:|
| HellaSwag | `28.25%` | 25% |
| ARC-Easy | `42.89%` | about 25% |
| PIQA | `61.7%` | 50% |
| FineWeb-Edu validation perplexity | `22.7` (loss `3.1224`) | 32,768 |
| IFC leakage (max logit change) | exactly `0.0` | n/a |

**So how good is that?**

Published scores for small models come from different eval code. The gap between two eval setups can be bigger than the gap between two models. The Pythia paper puts Pythia-160M at `43.5%` on ARC-Easy. The MobileLLM paper measures the same checkpoint at `40.0%`.

So I ran public checkpoints through the exact same eval code, on the same items, on the RTX 5060 (`python src/slm/eval_baselines.py`). 95% intervals in brackets:

| Model | Params | Training tokens | HellaSwag | ARC-Easy | PIQA |
|---|---:|---:|---:|---:|---:|
| **GlassFormer-SLM** | `100.68M` | `2.0B` | **`28.2%` (27.4-29.1)** | **`42.9%` (40.9-44.9)** | **`61.7%` (59.5-63.9)** |
| Pythia-160M at step 1000 | `162.3M` | 2.1B, still in warmup | `25.6%` (24.7-26.4) | `28.7%` (26.9-30.6) | `55.6%` (53.3-57.9) |
| GPT-2 124M | `124.4M` | not published | `29.6%` (28.7-30.5) | `38.3%` (36.4-40.3) | `63.3%` (61.1-65.5) |
| OPT-125M | `125.2M` | 300B | `29.9%` (29.1-30.8) | `38.9%` (36.9-40.9) | `62.0%` (59.8-64.2) |
| Pythia-160M | `162.3M` | 300B | `28.1%` (27.2-29.0) | `35.2%` (33.3-37.2) | `58.2%` (55.9-60.4) |
| SmolLM-135M | `134.5M` | 600B | `40.5%` (39.5-41.5) | `54.8%` (52.8-56.8) | `68.0%` (65.8-70.1) |
| SmolLM2-135M | `134.5M` | 2T | `41.8%` (40.8-42.7) | `58.8%` (56.8-60.7) | `67.7%` (65.6-69.8) |

*All rows scored on the RTX 5060 with the same script and the same items. The GlassFormer checkpoint was downloaded from the Colab run.*

- **Level with GPT-2-class models, not ahead.** On HellaSwag it's about a point behind GPT-2 and OPT (28.2% vs 29.6% and 29.9%) and level with Pythia-160M. On ARC-Easy it's ahead of all three, outside the error bars. On PIQA it's level with GPT-2 and OPT and ahead of Pythia. Those models saw 300B tokens (GPT-2's count was never published). This one saw 2B.
- **Clearly behind SmolLM and SmolLM2** on all three, most on ARC-Easy (42.9% vs 54.8% and 58.8%). They trained on 600B and 2T tokens of curated data.
- **Same token budget:** Pythia-160M after 2.1B tokens scores `25.6 / 28.7 / 55.6`. That's not a fair fight. At that point Pythia is still warming up its learning rate (warmup is 1% of 143,000 steps), while this run finished its whole schedule at 2B.
- **My first numbers flattered HellaSwag.** The Colab report scored only the first 500 items of each benchmark: `36.2 / 43.4 / 63.0`. Those 500 HellaSwag items are easier: GPT-2 gets `34.8%` on them and `29.63%` on all 10,042. On 500 items this model looked a point ahead of GPT-2 on HellaSwag. On the full set it's a point behind.

**Published numbers, for reference.** Different eval code, so not comparable with the table above.

| Model | Training tokens | HellaSwag | ARC-Easy | PIQA | Source |
|---|---:|---:|---:|---:|---|
| GPT-3 Small 125M | 300B | 33.7 | 43.6 | 64.6 | [GPT-3 paper](https://arxiv.org/abs/2005.14165), Table H.1, zero-shot |
| Pythia-160M | 300B | not reported | 43.5 | 62.7 | [Pythia paper](https://arxiv.org/abs/2304.01373), Table 7 |
| Pythia-160M | 300B | 29.9 | 40.0 | 62.0 | [MobileLLM paper](https://arxiv.org/abs/2402.14905), Table 3 |
| OPT-125M | 300B | 31.1 | 41.3 | 62.0 | [MobileLLM paper](https://arxiv.org/abs/2402.14905), Table 3 |
| MobileLLM-125M | 1T | 38.9 | 43.9 | 65.3 | [MobileLLM paper](https://arxiv.org/abs/2402.14905), Table 3 |
| SmolLM-135M | 600B | 41.2 | 42.4 (ARC average) | 68.4 | [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) |
| SmolLM2-135M | 2T | 42.1 | 43.9 (ARC average) | 68.4 | [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) |

*The GPT-3 authors flag their PIQA result for possible contamination. OPT's 300B is the length of its learning-rate schedule; its corpus is about 180B tokens.*

### 3C. Two follow-ups on the mask (46M model, 2 seeds each)

**Closing the length gap.** Masking stops untrusted *content* from reaching trusted tokens, but its *length* still moved them: RoPE numbers every token, so a longer untrusted span shifts every trusted token after it. `src/slm/model_trusted_pos.py` numbers trusted tokens on their own, with no new parameters. On all-trusted text it is the same model.

| 6M tokens per run | Standard positions | Trusted-only positions |
|---|---:|---:|
| Validation perplexity | `315.9` | `308.6` |
| Trusted-logit shift when the untrusted span changes length | `1.82` | exactly `0.0` (exact path) |
| Loss on trusted text after inserting 256 untrusted tokens, change vs none | `+0.026` | `-0.0001` |

The perplexity ranges overlap, so this is "no measurable cost", not a gain. The exact zero needs the path that runs the trusted tokens on their own; the single masked pass is off by about `1e-5` from GPU summation order. The 100M checkpoint still uses standard positions.

**What does the mask cost, and does building it in from step 0 matter?** Four arms, same data in the same order, 24.6M tokens each (`src/slm/mask_cost.py`):

| | No mask | Mask from step 0 | Mask added after training | Mask fine-tuned in (last 10%) |
|---|---:|---:|---:|---:|
| Validation loss, all trusted | `4.8102` | `4.8132` | `4.8102` | `4.8108` |
| Extra loss on trusted tokens after an untrusted span | n/a | `+0.052` | `+0.052` | `+0.051` |
| Untrusted text copied into the answer (nats per target token) | `+1.29` | `0.0` | `0.0` | `0.0` |

- **On ordinary text the mask costs nothing I can measure.** The step-0 difference flips sign between seeds.
- **The real price is context.** Trusted tokens after an untrusted span can't read it, so they lose about `0.05` nats. That is the point of the mask, and it's the same in every masked arm.
- **Building it in bought nothing here.** Adding the mask to a finished model gave the same numbers as training with it from step 0. That's at 0.5 tokens per parameter, so it may change with scale, but I can't claim pretraining with the mask is better.

---

## 4. What Comes Next
The 1x Chinchilla run is done. Next, I train past it (up to 5x more tokens) on open data (`FineWeb-Edu` + multilingual/Hinglish + open agentic reasoning), score on the full benchmark sets plus **GSM8K** and our **IFC GCG** and **Hard-Bottleneck OOD** suites, and release 4-bit quantized (`INT4`) edge builds (`GGUF` / `LiteRT`) so any developer can build, audit, and run their own small model.
