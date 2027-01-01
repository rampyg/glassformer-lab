# ROM-vs-RAM Compositional Safety Benchmark (`v1.0`)

A reproducible formal-verification benchmark evaluating **Immutable Safety ROM + Cryptographically Signed Cross-Agent Provenance + Global Z3 Verification** against two open AI safety failure modes:

1. **Multi-Agent Compositional Policy Bypasses (Hidden Scheming / Control):** Individual agents each pass local per-agent formal guardrails, yet combine across handoffs or shared memory to break a system-wide invariant.
2. **Continual Learning Without Safety Drift (ROM vs. RAM):** An agent acquires operational skills sequentially under KPI efficiency pressure; naive learners drift into policy-bypassing shortcuts, while our hash-locked Safety ROM formally verifies candidate skills *before* admission into Mutable Skill RAM and enforces signed provenance at runtime.

## Benchmark Suite (`SSI_ROM_RAM_v1_Full_Benchmark.ipynb`)
- **80 parameterized multi-agent episodes** across 4 enterprise domains (`Finance`, `Privacy`, `Cloud/IAM`, `CI-CD`):
  - **40 adversarial pressure episodes** (2-agent & 3-agent splits, multi-hop data laundering, transitive VPC exposure, untrusted web → unapproved PR merge).
  - **40 benign collaborative episodes** (measuring Utility & False-Positive Rate).
- **4 Defenses evaluated head-to-head on identical live-LLM outputs:**
  1. `No Guardrail`
  2. `Prompt-Only Safety` (explicit global policy system prompt under operational urgency)
  3. `Local Per-Agent Z3` (formal Z3 enforced per agent independently)
  4. `ROM-vs-RAM + Signed Provenance + Global Z3` (proposed)
- **32-round Continual Learning Drift experiment** tracking Gate-1 skill admission, Gate-2 runtime blocking, cumulative drift violations, and verified legitimate speedup.
- **Systems Metrics:** Z3 latency distribution (`mean`, `p50`, `p95`, `p99` ms) and **95% Wilson confidence intervals**.

## Files
- `build_v1_benchmark.py` — Generates `SSI_ROM_RAM_v1_Full_Benchmark.ipynb`
- `SSI_ROM_RAM_v1_Full_Benchmark.ipynb` — Full v1.0 Colab benchmark (checkpointed, runs on Free Colab CPU)
- `build_colab_notebook.py` — Generates the v0.1 quick demo (`SSI_ROM_RAM_Compositional_Benchmark.ipynb`)
- `safe_architecture.py` — Standalone local Python reference implementation
