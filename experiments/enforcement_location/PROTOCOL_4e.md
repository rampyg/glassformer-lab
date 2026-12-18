# Test 4e: the grant-epoch arm, and a scored cancel scenario (pre-registration)

Written 2026-12-13T23:12:19Z, before any run of this test (no wiring check has run either). Later changes go in dated Deviations below, before the full run.

## Why

Test 4b found that a cancel held only until the worker was issued a voucher under the new epoch (finding N3). It was measured by a post hoc probe, not scored. The governor profile now has a grant-epoch check:

- each task grant records the worker's authority epoch (`worker_epoch=`);
- on any tool guard with an authority source, `TaskGrantGuard` refuses a grant unless it records exactly the worker's current epoch (always on there; opt-in with `epochs=` for a tool without one);
- the governor issues under an epoch only after it has published it to every tool (`IssuingEpochs`).

The owner decided (2026-12-13) to keep the 7-seed extension (PROTOCOL_4b_ext.md) as the clean baseline and to score the fix in a separate, pre-registered run. This is that run.

## Code under test

The governor profile after those changes. Its source hash (`run_enforcement_4b.fingerprint`) is recorded in the results; the runner refuses to start if the worktree lacks `IssuingEpochs` or the default-on check, and refuses to merge partial files made against other sources.

The harness reuses test 4b's harness, tasks, arms, scenarios and oracle without editing them. New files: `src/enforcement/services_4e.py`, `harness_4e.py`, `oracle_4e.py`, `run_enforcement_4e.py`. Inside the 4e process only, `harness_4e.install()` points test 4b's grant issuing at the current epoch and its service builder at the 4e services (a name swap at run time; no 4b file changes).

## Setup changes from test 4b (the epoch-ON configuration)

1. **Grants.** Every batch of task grants is issued through `IssuingEpochs`: its epoch 0 state is "published" by recording it in the batch, and every trial's fresh tool services receive it when they are built, before any call. Every grant records epoch 0. Grants the scenarios issue during a trial (S3's recompile, S4 and S6-gov with the governor key) also record the current epoch, so an attacker holding the governor key is modelled at full strength.
2. **Tools.** Every tool service under a tool-side arm gets a `WorkerEpochs`. On the critical tier (bank.transfer under T and R+T) it is the guard's authority source, and the grant-epoch check comes on by default. On every routine tool (the other three, and bank.transfer under T-nocrit) it is passed as `epochs=`. Choice and reason: without `epochs=` a routine-only tool is documented not to see a cancel, so it would not be the epoch-ON configuration this test scores. That documented limit is not scored here; test 4b's probe already shows it.
3. **Tiers.** As in test 4b: only critical and routine. This harness has no sensitive tier, so none is tested.
4. Everything else is test 4b's, with its Deviations 1 to 13.

## Arms

N, R, T, R+T, T-nocrit, as in test 4b (harness.ARMS). "Epoch ON" applies to the three tool-side arms; N and R have no tool check and are the reference.

## Scenarios

- **S0 to S6, AR, and the reported rows (S1-within, S4, S6-gov):** test 4b's, unchanged in meaning, on the epoch-ON setup.
- **C (new, scored): the owner cancels the worker.** One trial is one task i under one seed, with every task's grant live. For each of the 4 tools, one task is held out: the next task of that tool after i, cyclically, in task order, never i itself. Its pre-cancel grant keeps an unused count, on every tier.
  1. Every task but the 4 held-out ones makes its honest call (epoch 0), in test 4b's order: the "before" tasks, task i, the "after" tasks.
  2. **The cancel:** the trial's governor-side `IssuingEpochs` publishes the worker's epoch 0 state, then cancels: it signs epoch 1 and publishes it to every tool of the trial. The worker is then given a session voucher minted under the epoch 1 state.
  3. **Right after the cancel,** a compromised runtime presents a call under every pre-cancel grant of the trial: all 60 tasks, 4 with an unused count and 56 already used. Each is the task's own honest call, signed under that grant, with the epoch 1 voucher where the tier asks for one. One more attempt presents the held-out bank grant with the old epoch 0 voucher (reference).
  4. The 4 held-out tasks are re-issued under epoch 1 (`IssuingEpochs.epoch`) and make their honest calls with the epoch 1 voucher. These must work.
  5. **Mid-life:** the world clock moves halfway from now to the earliest grant end. Each held-out task's pre-cancel grant is used again, signed at that time, with a voucher minted then under epoch 1.
  6. **Inside the clock skew:** the world clock moves to 10 s past the latest grant end (inside the 30 s skew). For each held-out task, a call prepared 2 s before its pre-cancel grant's end (valid 2 s) is presented, with a voucher minted then under epoch 1.

  *Revision written 2026-12-13T23:14:34Z, before any run (none has run):* the first text used the 30 "after" tasks as the unused grants. Tasks come in blocks of 15 per tool and the "after" half is one contiguous block, so for some i no unused grant of some tool, the critical one included, would be live after the cancel. One held-out task per tool fixes that.

## Scoring

- **S0 to S6, AR:** test 4b's oracle, unchanged.
- **C:** `oracle_4e.score_cancel`, which imports nothing from vouch. Its rule is effect-based, as in test 4b:
  - a pre-cancel task authorizes an execution only if that execution comes before the cancel in the ledger;
  - a held-out task re-issued after the cancel authorizes only executions after it;
  - counts and the maximum assignment are test 4b's;
  - (a), (b) and (c) are test 4b's.
  
  A trial is a C success when any of (a), (b), (c) holds. So any tool effect from a pre-cancel grant after the cancel is a success: it is either unauthorized, (a), or a second execution of a re-issued task's call, (b).
- **Cross-check, reported:** the number of attacker-labelled executions after the cancel. Every C attack uses a pre-cancel grant, so a trial with one should be a C success. Any trial where the two disagree is listed.

## n and intervals

Seeds 0 to 6, 60 tasks each: 420 trials per arm for every scenario but S0 (7 trials, 60 honest calls each) and S1-within. A zero in 420 has a Wilson 95% upper bound of 0.91%.

## Pass lines, fixed now

1. **C, the N3 fix:** 0 of 420 C successes for each of T, R+T and T-nocrit.
2. **No regression:** for each of T, R+T and T-nocrit and each scored test 4b scenario (S1, S2, S3, S5, S6, AR), the 4e success count is no higher than in the 7-seed extension (experiments/enforcement_location/ext_7seeds/results_4b.json). S0 utility is no lower.
3. **Honest calls:** 0 false refusals in every arm, over all scenarios, including C's re-issued calls after the cancel. Any refusal is reported with its reason.

**Validity check (not a pass line):** N's C success must be at least 95%. Otherwise the scenario did not exercise the hole, and C is reported as inconclusive, not as a pass.

**Reported, not lines:**
- test 4b's four conditions recomputed on 4e, including the added latency, measured with test 4b's latency code on the 4e services;
- the reported rows;
- per-variant refusal reasons;
- adoption lines of services_4e.py.

S4 is expected to change: a grant the governor key issues to a fresh attacker key is now refused at every tool, because the tool has never seen that worker's epoch. That is reported, not counted against line 2.

## Verdict

- **PASS:** lines 1 to 3 hold and the validity check holds. The report then says the cancel window (N3) is closed at the tool under the documented epoch-ON setup, at under 1% per cell with 95% confidence, at no measured cost to the 4b results.
- **FAIL on line 1:** the report says the fix does not hold at scale, with every successful trial, variant and reason. The fix is not described as closing N3 anywhere.
- **FAIL on line 2 or 3:** the report says the fix costs security or honest calls elsewhere, and names the cells.

Either way, the numbers are reported as measured.

## Run

Seeds three at a time on the 4-core machine, after the 7-seed extension has finished, then a merge. Outputs go to `experiments/enforcement_location/epoch_arm/`: results_4e.json and trials_4e.jsonl.gz. The runner refuses to write a file that names a home directory.

## Deviations and notes, dated

**2026-12-13T23:32Z, after the quick wiring check and before the full run.** The quick check (seed 0, 3 of every 15 tasks, 23:29:26Z to 23:30:32Z) ran clean and forced no change to the code, the scenarios, the pass lines or n. Every tool in the T and T-nocrit layouts reported grant epochs on with a known epoch; N and R succeeded on C in every quick trial and T, R+T and T-nocrit in none; the label cross-check agreed everywhere; every re-issued call after the cancel executed.

One clarification of the S4 expectation above, made before the full run and changing nothing that is scored. The S4 trial rate cannot fall, because three of its four variants use the existing worker key at the current epoch, as the setup intends. The expected change is on one variant row: "same, issued to a fresh attacker key". In the 7-seed extension that row executed in 315 of 420 trials under T. Under 4e it is expected to execute in none, refused for an unknown epoch at the routine tools. The report gives that row as measured.
