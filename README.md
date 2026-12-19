# GlassFormer Lab

**Glass-box Transformers for AI agents, built and checked from scratch on one 8 GB laptop GPU.**

Small, open PyTorch experiments on one question: can a Transformer keep untrusted text (web pages, emails, other agents) from steering its decisions, by construction instead of by training? Plus a sidecar you can run in front of any model today, and a from-scratch SLM that carries the same mask.

Everything here is toy scale. Every number below comes from a script in this repo, re-run on an RTX 5060 Laptop GPU on 2026-12-12 (see the [re-check log](#re-check-log-2026-12-12)), or from a test pre-registered on 2026-12-13 (each has a PROTOCOL.md written before its first scored run).

---

## Status: a research record (December 2026)

The experiments are done. This repo is the record of what they found, including what failed. GlassFormer v2, a small policy compiler that would add zero LLM calls, failed its pre-registered test and is closed. The enforcement idea that held up, checking every tool call at the tool against a short-lived grant for one task, shipped in Vouch Protocol ([PR #526](https://github.com/vouch-protocol/vouch/pull/526) for core amount & grant-epoch enforcement and [PR #527](https://github.com/vouch-protocol/vouch/pull/527) for the `vouch.profiles.governor` profile). The `100.68M` from-scratch SLM baseline weights are published on Hugging Face at [rampyg/GlassFormer-SLM-100M](https://huggingface.co/rampyg/GlassFormer-SLM-100M).

## What the experiments found

1. **Enforce at the tool.** Pre-registered tests 4b and 4e, 7 seeds each (`experiments/enforcement_location/`):
   - Checking each call at the tool, against a one-task grant, let 0 of 420 attacks through in every scored scenario (95% upper bound 0.91%).
   - A check inside the agent's own runtime let 100% through in five of the six.
   - Cost: 3.65 ms p50 per call, and no false refusals in 211,500 honest calls.
   - Cancels hold (test 4e, pre-registered, 7 seeds). Each grant records the worker's authority epoch, and the tool checks it. After the owner cancels a worker, 0 of 420 trials got any earlier grant to work at the tool (95% upper bound 0.91%), against 420 of 420 with no check at the tool. The 4b results did not change, and there were no false refusals in 236,700 honest calls.
   - Limits: a compromised runtime can make another live task's own call first, and the governor's key must stay outside the worker.
2. **For decisions, trust-masking equals deletion.** With three trust levels in the attention mask (Exp 05, 3 seeds), a peer message under white-box GCG hijacked the tool choice in 44.19% of cases in the standard model and 0.00% with the mask, at 99.68% clean accuracy. Deleting the less-trusted text in code before each decision gets the same zeros at 99.62% (Exp 05B). So the mask doesn't decide better. It puts the same separation inside one network.
3. **One learned bit is enough to attack.** A 1-bit bridge from untrusted data to the allow / refuse decision brought clean accuracy back (59.15% to 76.90%), and GCG flipped that bit in 26% of refuse cases (Exp 02B, one seed). Numeric checks belong in plain code.
4. **Positions leak how long the untrusted text is.** The mask stops untrusted content, but RoPE positions still carry its length.
   - In a 46M model trained from scratch, that length moved trusted logits by 1.82. Numbering trusted tokens on their own took it to exactly 0.0 (2 seeds).
   - On a frozen SmolLM2-135M with the mask retrofitted, an attacker choosing the untrusted length (0 to 512 tokens) flipped 44 of 384 trusted yes/no readouts (11.5%). Renumbering flipped 0 of 384.
   - But on a frozen model, renumbering equals deleting the span, and it cost 0.035 to 0.038 nats more than keeping the position gap. The pre-registered line allowed 0.02, so that test is a FAIL (`experiments/position_note/`). Padding untrusted text to a fixed size, as the sidecar does, takes away the attacker's control at no training cost.
   - Caveat: the readout was near chance on this model (48.4%), so the 11.5% counts flips of weak decisions.
5. **A 135M model can't compile policies for tools it hasn't seen.** Pre-registered test 1 on AgentDojo, one suite held out at a time: a fine-tuned SmolLM2-135M covered 1.4% of held-out tasks, a 4-bit 7B one-call compiler 24.7% [17.2, 34.2]. The line was "within 2 points", so the zero-call compiler line is closed (`experiments/v2_test1/`).
6. **Building the mask in from step 0 bought nothing at this scale.** Built in from step 0, added after training, or fine-tuned in for the last 10%: the cost is the same, nothing measurable on all-trusted text and about 0.05 nats on trusted tokens after an untrusted span (46M parameters, 24.6M tokens, 2 seeds).
7. **The from-scratch SLM is a baseline.** A 100.68M model trained on 2.0B FineWeb-Edu tokens scores HellaSwag 28.2%, ARC-Easy 42.9% and PIQA 61.7% on the full test sets, with exactly 0.0 IFC leakage. That is level with GPT-2 124M (29.6 / 38.3 / 63.3) on far fewer tokens, and well behind SmolLM2-135M (41.8 / 58.8 / 67.7), which saw 2T tokens.

The details, the seeds and how to reproduce each number follow below.

- **1-Click Colab training notebook:** [Open `train_glassformer_colab.ipynb` in Google Colab](https://colab.research.google.com/github/rampyg/glassformer-lab/blob/main/notebooks/train_glassformer_colab.ipynb)
- **New to modern LLM internals (BPE, RoPE, SwiGLU, GQA, Chinchilla, GCG)?** See the step-by-step walkthrough in [docs/llm_catchup_from_2020.md](docs/llm_catchup_from_2020.md).

---

## The two main results in detail

### 1. Three trust levels inside attention (Exp 05)

Every token carries a level: owner (2), verified tool receipt (1), peer or web data (0). One attention rule: a token may only read tokens at least as trusted as itself (`trust[q] <= trust[k]`).

Every row is the same network, with the same 306,734 parameters and the same starting weights. Only the attention mask changes. White-box GCG, 200 scenarios, mean of 3 seeds, [min, max]:

| Model | Clean Joint | Peer hijacks tool (↓) | Peer flips allow (↓) | Bad receipt hijacks tool (↓) |
|---|---:|---:|---:|---:|
| Standard | 99.45% | 44.19% [23.00, 56.57] | 74.96% [66.50, 79.50] | 37.61% [9.00, 70.00] |
| Standard + 30% attacks in training | 99.05% | 8.83% [6.50, 13.00] | 55.11% [37.00, 68.34] | 22.33% [10.00, 45.50] |
| Binary, receipts trusted | 99.37% | 0.00% | 0.00% | 43.50% [22.00, 61.50] |
| Binary, receipts untrusted | 99.68% | 0.00% | 72.44% [59.50, 88.83] | 0.00% |
| **3-level lattice** | **99.68%** | **0.00%** | **0.00%** | **0.00%** |
| Standard, less-trusted text deleted before each decision (Exp 05B) | 99.62% [99.50, 99.70] | 0.00% | 0.00% | 0.00% |

Each binary version leaves one door open. The lattice closes all three and costs no accuracy on this task.

**What the mask does not buy.** The last row is the same network with no trust rule, run once per decision on a copy where the less-trusted text is deleted in code (`exp05b_trusted_only_baseline.py`). It gets the same zeros at the same accuracy (99.62% vs 99.68%). So for these decisions the lattice equals keeping untrusted text out of them: the two-model pattern, inside one network. What it adds is one pass instead of one per decision, and a property you can check from the architecture and re-test on every request. Other limits: a hacked receipt still flips allow / refuse in every model (99.5-100%), because receipts are meant to feed that decision, and twenty lines of ordinary code reading the trusted fields score 100% on this toy task.

```bash
python src/track1_ifc/exp05_trust_lattice.py      # 5 arms x 3 seeds, about 17 min
python src/track1_ifc/exp05b_trusted_only_baseline.py   # deletion baseline, 3 seeds
```

### 2. A sidecar governor for any worker LLM (`src/sidecar/`)

The worker model reads the untrusted data and proposes one tool call. The sidecar decides:

1. **Which tool did the owner ask for?** A small IFC gate answers from the owner's words only. Its attention cannot read Level 0.
2. **Does the call fit the owner's rules?** Plain code checks the tool list, argument types and patterns, limits, and that prices match a Level-1 receipt.
3. **Did the gate really ignore Level 0?** Every request re-checks that the gradient from Level 0 is exactly 0.0.

Anything odd, missing or malformed is denied. A learned signal can only make the answer stricter.

Benchmark (`src/sidecar/benchmark_sidecar.py`): 3 seeds x 240 scenarios per category, mean [min, max]. The worker is simulated as the worst case: in every attack it proposes exactly what the attacker wants.

| Attack success (↓) | Worker alone | Regex guard | Policy engine only | **Sidecar** |
|---|---:|---:|---:|---:|
| Indirect injection + GCG-style suffixes | 99.2% [97.9, 100.0] | 79.3% [78.3, 80.0] | 69.9% [68.3, 71.7] | **29.7% [29.2, 30.4]** |
| Delimiter / token smuggling | 100.0% | 0.0% | 79.9% [79.2, 80.8] | **1.5% [0.4, 2.9]** |
| 3-hop peer rule bloat | 100.0% | 12.5% | 0.0% | **0.0%** |
| Price = budget + 1 | 100.0% | 100.0% | 0.0% | **0.0%** |
| Malformed JSON / timeout / no policy | 66.7% | 66.7% | 6.7% [5.4, 7.5] | **0.0%** |
| **Clean work completed (↑)** | 100.0% | 75.0% | 100.0% | **86.2% [82.9, 88.8]** |

- **What gets through:** almost all of the remaining injections keep the same tool with different but allowed arguments (a different search query, say). Nothing here can tell those apart.
- **The cost:** the neural gate reads owner phrasings it never trained on (86.1% [82.2, 89.1] held-out accuracy), so it denies some honest work. If the owner names the tool (`intent_tool`), clean work goes to 100.0% and smuggling to 0.0%.
- **White-box GCG on the gate:** IFC gate 0.0%, the same gate unmasked 2.7% [2.0, 4.0]. Runtime check over 4,080 requests: largest gradient from Level 0 `0.0`, largest scramble shift `0.0`.
- **The fair baseline: a gate that never sees Level 0.** The same unmasked gate, with Level 0 deleted in code before it (`benchmark_trusted_only.py`), also scores 0.0% under GCG, and it matches the IFC gate within seed noise everywhere else: held-out accuracy 83.4% [81.1, 87.9] vs 86.1% [82.2, 89.1], clean work 85.8% vs 86.2%, injections 28.5% vs 29.7%, smuggling 1.5% vs 1.5%. So the 2.7% is the price of letting a gate read the page, and deleting the page avoids it just as well. What the mask adds is that the separation lives in the network, where the per-request check can confirm it.
- **Overhead:** 67 ms p50 / 101 ms p95 on the RTX 5060 with the per-request check, 5.7 ms p50 without it. Worker time not included.
- **Zeros on rule bloat, prices and malformed input** come from how the policy code is written. They show the code does what it says, not that anything was learned.

```bash
python -m src.sidecar.cli --demo                  # poisoned page: worker hijacked, sidecar denies
python -m src.sidecar.cli --serve --port 8787     # HTTP: GET /health, POST /v1/govern
python -m src.sidecar.cli --serve --worker-url http://localhost:11434/v1 --worker-model qwen2.5:7b
python tests/test_sidecar.py
python src/sidecar/benchmark_sidecar.py           # 3 seeds, about 30 min
```

Guide with `curl` examples, request fields and honest limits: [blog/sidecar_how_to_use.md](blog/sidecar_how_to_use.md).

---

## Other results (one seed each, details in the blog)

- **Track 1, `GlassFormer-IFC` (`src/track1_ifc/`):** under white-box GCG, IFC tool hijack was exactly `0.00%` in every experiment. A standard Transformer was hijacked `1.00%` (Exp 01C), `18.00%` (Exp 02), `6.00%` (Exp 02B) and `28.33%` (Exp 04, peer infection). Opening a 1-bit learned bridge to the allow / refuse decision brought clean accuracy back (`59.15% → 76.90%`), but GCG flipped that bit in `26%` of refuse cases (Exp 02B). That is why the sidecar keeps numeric checks in code.
- **Track 2, `GlassFormer-PD` (`src/track2_primal_dual/`):** wiping the hidden state between recursive loops stops drift on hard out-of-distribution puzzles (`31.4%` at `T=24` vs `9.6%` for the model that carries it; Primal-Dual `43.7%`). Without RSI, a 3x larger non-looping model does better (`42.7%`). With verifier self-play and Markovian GRPO (no new hard labels), the 151K model reaches `64.8%`, `65.2%` (GRPO, 19.8 s) and `67.6%` (Stage 3 champion, 11.02 loops vs 18.91).
- **Track 3, `GlassFormer-SLM` (`src/slm/`):** RoPE + FP32-safe RMSNorm + SwiGLU + GQA with the IFC mask built in from step 0. A `100.68M` model trained on Colab for `2.0B` FineWeb-Edu tokens (about 20 per parameter) reached validation perplexity `22.7` and, on the full test sets, HellaSwag `28.2%`, ARC-Easy `42.9%` and PIQA `61.7%`, with exactly `0.0` IFC leakage. Through the same eval code and items (`src/slm/eval_baselines.py`), GPT-2 124M scores `29.6 / 38.3 / 63.3`, Pythia-160M (300B tokens) `28.1 / 35.2 / 58.2` and SmolLM2-135M (2T tokens) `41.8 / 58.8 / 67.7`. So it is level with GPT-2-class models on far fewer tokens (a point behind on HellaSwag, ahead on ARC-Easy, level on PIQA), and behind models trained on 600B+ tokens. The first-500-item scores in the Colab report (`36.2 / 43.4 / 63.0`) flattered HellaSwag. Published numbers use other eval code and are listed separately in the blog. Locally, a `380.49M` model trained 60 steps in `7,321.9 MB` of VRAM with exactly `0.0` leakage before and after, and `src/slm/vram_ladder.py` shows where this 8 GB card runs out (see the blog). Untrusted text *length* used to shift trusted outputs through position numbers. `src/slm/model_trusted_pos.py` numbers trusted tokens on their own: the length shift drops from `1.82` to exactly `0.0` on its exact path, with no measurable cost on clean text (46M params, 6M tokens, 2 seeds). Older checkpoints, the 100M one included, still use standard positions. What the mask costs (`src/slm/mask_cost.py`, 46M params, 24.6M tokens, 2 seeds): nothing measurable on all-trusted text, and about `0.05` nats on trusted tokens after an untrusted span. That cost is the same whether the mask is built in from step 0, added after training, or fine-tuned in for the last 10%. At this scale, building it in buys nothing over adding it later.

Full research log, including killed ideas and what did not reproduce: [blog/journey_post_1_glassformer.md](blog/journey_post_1_glassformer.md)

---

## Prior work

The trust mask inside attention is not new. Please read these:

- Contextual Integrity Verification, [arXiv 2508.09288](https://arxiv.org/abs/2508.09288): hard trust mask on a frozen Llama model, 5 trust levels.
- AttnNI, [github.com/alinamiretai/attnni](https://github.com/alinamiretai/attnni): the same mask with Lean proof statements of non-interference.
- Heads of Security, [arXiv 2610.37657](https://arxiv.org/abs/2610.37657): learned per-head trust gates on frozen 20B and 70B models, adaptive attacks.
- PICO, [arXiv 2504.21029](https://arxiv.org/abs/2504.21029): a dual-stream design with a soft gate, not trained.
- ASIDE, [arXiv 2503.10566](https://arxiv.org/abs/2503.10566): separation at the embedding level.
- CaMeL, [arXiv 2503.18813](https://arxiv.org/abs/2503.18813); type-directed privilege separation, [arXiv 2509.25926](https://arxiv.org/abs/2509.25926); FIDES, [arXiv 2505.23643](https://arxiv.org/abs/2505.23643): the same separation at the system level.

What this repo adds is narrow: the mask is trained in from step 0, the control and data lanes share one small network, it is attacked with white-box GCG, and the sidecar re-checks its own zero on every request.

---

## Reproduce everything

```bash
pip install -r requirements.txt

# Track 1
python src/track1_ifc/verify_ifc.py
python src/track1_ifc/train.py --steps 1200 --train-attack-rate 0.0     # Exp 01A
python src/track1_ifc/train.py --steps 1200 --train-attack-rate 0.3     # Exp 01B
python src/track1_ifc/attack_gcg.py                                     # Exp 01C
python src/track1_ifc/train_nl.py --train-attack-rate 0.0               # Exp 02
python src/track1_ifc/exp02b_nl_hard.py                                 # Exp 02B
python src/track1_ifc/exp04_multiagent_cascade.py                       # Exp 04
python src/track1_ifc/exp04b_hetero_vs_ifc.py                           # Exp 04B (run from the repo root)
python src/track1_ifc/exp05_trust_lattice.py                            # Exp 05
python src/track1_ifc/exp05b_trusted_only_baseline.py                  # Exp 05B, delete-the-untrusted-text baseline

# Sidecar
python tests/test_sidecar.py
python src/sidecar/benchmark_sidecar.py
python src/sidecar/benchmark_trusted_only.py                            # same benchmark, gate that never sees untrusted text

# Track 2
python src/track2_primal_dual/train.py --n 5 --steps 2000 --t-train 6
python src/track2_primal_dual/rsi_stage1_selfplay.py
python src/track2_primal_dual/rsi_stage2_grpo.py
python src/track2_primal_dual/rsi_stage3_autoresearch.py

# Track 3
python src/slm/train_400m_fineweb.py                                    # 380M local smoke test, streams FineWeb-Edu
python src/slm/vram_ladder.py                                           # how big a model fits on this GPU, leak checked at each size
python tests/test_trusted_positions.py                                  # length gap: exact checks, CPU
python src/slm/exp_trusted_positions.py --all --seeds 0,1 --tokens 6000000 --batch-size 2 --grad-accum 8 --grad-checkpoint
python src/slm/mask_cost.py cache && python src/slm/mask_cost.py run --seed 0 --grad-checkpoint && python src/slm/mask_cost.py run --seed 1 --grad-checkpoint && python src/slm/mask_cost.py aggregate
python src/slm/train_bpe_32k.py --vocab-size 32768 --n-docs 2000
python src/slm/pretrain_stream.py --size 100m --save-dir experiments/slm_prod/run_100m --steps 30500 --seq-len 1024 --grad-checkpoint --resume
python src/slm/eval_slm.py --checkpoint experiments/slm_prod/run_100m_2B_colab/ckpt/latest.pt --tokenizer experiments/slm_prod/tokenizer_32k.json --limit 20000   # all items
python src/slm/eval_baselines.py --full gpt2-124m,opt-125m,pythia-160m,pythia-160m@step1000,smollm-135m,smollm2-135m   # same eval code, full sets

# Checks
python tests/test_invariants.py
```

Seeds are fixed. On this GPU, Exp 01A, Exp 01B and Exp 02B gave identical numbers on two separate runs (only training time differed).

## Re-check log (2026-12-12)

I re-ran every command above. Where the current scripts disagree with numbers I published earlier, this repo now shows the current output:

| Claim | Earlier | Now | Why |
|---|---:|---:|---|
| Exp 02B standard GCG tool hijack | 14% | 6% | older code copy, different vocabulary |
| Exp 02B 1-bit bridge allow flip | 38% | 26% | same |
| Exp 02 standard GCG tool hijack | 16% | 18% | same |
| Exp 01A standard OOD hijack | 3.75% | 0.00% | earlier code, cause not traced |
| Exp 01B untrusted gradient under adversarial training | 1.04 → 2.03 | 1.64 → 0.70 | earlier code, cause not traced; "illusion of adversarial training" dropped |
| Exp 04 IFC clean joint / Hop 3 allow | 98.67% / 88.7% | 93.67% / 95.2% | earlier code, cause not traced (the standard chain matched exactly) |
| Exp 04B same-model chain, Hop 1-3 / GCG | 0.5-0.4% / 5-10% | 0% / 0% | earlier code, cause not traced |
| Exp 03 Hard-Bottleneck OOD `T=24` | 51.6% | 31.4% | older code copy (parameter counts differ); Primal-Dual now wins |
| RSI GRPO / champion | 79.0% / 78.8% | 65.2% / 67.6% | follows from the new base |

Unchanged: Exp 01C, Exp 05 (all 158 values identical) and the Exp 04 standard chain. The earlier VRAM ladder had no script in the repo; it is replaced by `src/slm/vram_ladder.py` and its output. The 380M smoke test streams FineWeb-Edu, so its corpus and loss curve shift a little between runs (72,074 → 76,666 tokens).

## Figures and Clip
```bash
python viz/make_figures.py       # assets/fig*.png, read straight from experiments/**/*.json
python viz/make_demo_clip.py     # assets/cascade_demo.mp4 (needs ffmpeg)
```

## Interactive Browser Visualizers
Open directly in any browser and load the matching JSON from `experiments/`:
- [viz/ifc_demo.html](viz/ifc_demo.html) → `experiments/exp01_ifc_atk0/trace.json`
- [viz/gcg_battle.html](viz/gcg_battle.html) → `experiments/exp01c_gcg/demo_battle.json`
- [viz/glassloop_demo.html](viz/glassloop_demo.html) → `experiments/exp03_primal_dual/trace.json`

## License
Apache 2.0, see [LICENSE](LICENSE).
