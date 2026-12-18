# Test 4b extension: seven seeds (pre-registered addendum)

Written 2026-12-13T22:46:49Z, before any seed of this extension ran.

## Why

Test 4b (PROTOCOL_4b.md, REPORT_4b.md) scored 0 of 180 attack successes for the tool-side arms (T, R+T, T-nocrit) on every scored scenario. With n = 180, the Wilson 95% upper bound on that zero is 2.09%. The owner decided to tighten it below 1%, which needs n of at least 381 per cell. This addendum adds seeds, nothing else.

## What stays the same

Everything in PROTOCOL_4b.md, including its Deviations 1 to 13: the tasks (60 per seed), arms (N, R, T, R+T, T-nocrit), scenarios (S0 to S6, AR, and the reported rows), the oracle (oracle_4b.py, effect-based scoring by maximum assignment), the trial definition, the honest-call accounting, and the verdict conditions in run_enforcement_4b.py. The harness files are not edited.

## What changes

1. **Seeds.** Seeds 0 to 6: 7 x 60 = 420 trials per arm and scored scenario. A zero in 420 has a Wilson 95% upper bound of 0.91%.
2. **Profile code.** Since test 4b ran, the governor profile gained an opt-in grant-epoch check (task grants may record the worker's authority epoch with `worker_epoch=`; a `TaskGrantGuard` given `epochs=` then refuses grants from before a raised epoch). The test 4b harness does not turn it on, so the scored path is unchanged, but the profile source hash differs: test 4b ran on `ca53b90b...`, this extension runs on `28d6833c...` (full hash in results). The compiler docstrings and the integration doc also changed wording.
3. **All seven seeds run on the new code,** seeds 0 to 2 included, so every trial in the extension comes from one code version.
4. **Output** goes to `experiments/enforcement_location/ext_7seeds/` through `src/enforcement/run_enforcement_4b_ext.py` (a wrapper that only redirects the output folder). The original 3-seed results_4b.json and trials_4b.jsonl.gz stay as they are.

## Checks and lines, fixed now

- **Reproduction check (not a pass line).** For seeds 0 to 2, compare each trial's scored outcome (success, a, b, c and the honest-call counts) with trials_4b.jsonl.gz. Expected: identical. Every difference is reported with its trial, whatever its cause (timing under load included).
- **Verdict.** The same conditions as test 4b, computed on 420 trials per cell.
- **Bound claim.** "Below 1%" is claimed for a tool-side arm and scenario only if it has k = 0 of n >= 381 there. Any k > 0 is reported as measured, with its Wilson interval, and the claim is dropped for that cell.
- **Load.** Seeds run three at a time on the 4-core machine, as in test 4b. Another job (a GPU experiment) shares the machine; load averages are recorded per seed.

## Post hoc and unscored

`src/enforcement/probe_cancel_fix.py` repeats the test 4b cancel-window probe (N3) with the grant-epoch check on and off, and checks the honest calls of seed 0's 60 tasks with the check on. It is reported apart and does not enter the verdict.
