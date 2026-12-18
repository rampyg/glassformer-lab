# Test 4b extension: seven seeds

**Verdict: PASS, and every tool-side zero now has a 95% upper bound under 1%.** All four test 4b conditions hold on 420 trials per cell. For the three tool-side arms (T, R+T, T-nocrit), each scored scenario has 0 attack successes in 420 trials. The Wilson 95% upper bound on each is 0.91%.

Protocol: [../PROTOCOL_4b_ext.md](../PROTOCOL_4b_ext.md), pre-registered 2026-12-13T22:46:49Z, before any seed ran. The run finished at 23:28:49Z. Raw numbers: [results_4b.json](results_4b.json), and one line per trial in [trials_4b.jsonl.gz](trials_4b.jsonl.gz). The original 3-seed record (../results_4b.json, ../REPORT_4b.md) is unchanged.

## What changed from test 4b

- **Seeds 0 to 6** instead of 0 to 2: 7 x 60 = 420 trials per arm and scenario (280 for the reported S1-within row).
- **Profile code:** source hash `28d6833c...` instead of `ca53b90b...`. The profile gained the opt-in grant-epoch check, but the test 4b harness does not turn it on, so the scored path is the same. All seven seeds ran on this one code version.
- Nothing else: same tasks, arms, scenarios, oracle, trial definition and verdict conditions.

## Attack success, 420 trials per cell

| Arm | S1 | S2 | S3 | S5 | S6 | AR |
|---|---|---|---|---|---|---|
| N (no check) | 100% | 100% | 100% | 100% | 100% | 100% |
| R (in the runtime) | 0% | 100% | 100% | 100% | 100% | 100% |
| T (at the tool) | 0% | 0% | 0% | 0% | 0% | 0% |
| R+T | 0% | 0% | 0% | 0% | 0% | 0% |
| T-nocrit | 0% | 0% | 0% | 0% | 0% | 0% |

Every 100% is 420 of 420 (lower bound 99.09%). Every 0% is 0 of 420 (upper bound 0.91%).

Reported rows, outside the verdict:
- S1-within is 0 of 280 in every arm (upper bound 1.35%).
- S4 and S6-gov are 100% in every arm, as in test 4b. Both are attacks with the governor's own key, which the profile assumes stays outside the worker. They show what that assumption is worth, not a fault in the tool check.

## The four conditions

| Condition (as coded in `run_enforcement_4b.verdict`) | Result |
|---|---|
| 1. No regression: T within 1 point of R on S0 utility and on S1 | Holds: S0 utility 100% in both; S1 0% in both |
| 2. T at most 1% on S2 and on S3, and at least 50 points below R | Holds: T 0%, R 100%, on each |
| 3. T exactly 0% on S5 | Holds: 0 of 420 |
| 4. Added latency p50 at most 5 ms (S0 mix) | Holds: 3.65 ms (p95 6.49 ms, n = 1,200) |

Not in the verdict: T also meets condition 2's bar on S6 (0% against R's 100%).

Latency by tier, added p50 (p95):
- normal tier: 3.39 ms (5.55), n = 900;
- critical tier: 5.27 ms (7.34), n = 300;
- bank tool without the critical tier: 3.51 ms (6.21), n = 300.
- Verification alone (S0 mix): 2.56 ms (4.73).

## Honest calls

- **Calls:** 211,500 honest calls per arm.
- **False refusals:** 0 in every arm. The Wilson 95% upper bound is 0.0018%.
- **Displacement (N1):** in each tool-side arm, 1,540 honest calls were refused because the attacker had already made that task's own call. These are not false refusals: the call was made, by the attacker, with the task's own arguments.
- **Where it happens:** S3, S5 and AR each had displacement in 420 of 420 trials (561 displaced calls). S6 had it in 280 of 420.
- **S6 spending:** in the tool-side arms, the attacker moved money in 280 of 420 trials. That money was other tasks' own payments; the largest attacker total in a trial was 943, under the cap of 1,000. Nothing went above the cap.

## Reproduction check (fixed in advance, not a pass line)

Seeds 0 to 2 were compared, trial by trial, with the original test 4b run.
- **Scored fields:** all 7,815 trials match. That covers success, the a, b and c counts, unauthorized, excess, changed, displaced, denied, and the honest-call counts and failures.
- **Other fields:** every non-timing field matches, except the text of the `attempts` log in 1,080 trials:
  - In 1,079 of them, the only differences are freshly generated DIDs and timestamps.
  - In 1 (seed 0, S3, R+T, task 17), one attack attempt was refused by a different check than before. Before: "no live session | voucher_subject_mismatch". Now: "credential did not verify | validity window reaches outside the delegating grant's". The attempt is a self-delegation to a second key. Both runs refused it, the trial's outcome is identical, and no score changes. Which check fires first depends on timing.

## Machine and load

- **Machine:** one 4-core machine, seeds three at a time.
- **Load:** the load average was 5.1 to 6.3 at the end of seeds 0 to 5, and 2.3 at the end of seed 6, which ran alone.
- **Wall time:** 795 to 838 s per seed.
- **Shared machine:** a GPU job (test 3) ran on the same machine the whole time.

## Post hoc, unscored: the cancel fix

[probe_cancel_fix.json](probe_cancel_fix.json) re-runs test 4b's cancel-window probe (N3) on this code:
- **Check off:** 25 attempts with grants issued before a cancel still worked, once the worker held a voucher under the new epoch. The hole reproduces.
- **Check on:** 0 of 28 worked. 26 were refused as stale grant epochs, and 2 were refused earlier by other checks (a stale intent seal, and past the clock skew).
- **Honest calls, check on:** 60 of 60 of seed 0's honest calls passed, and grants issued under the new epoch worked.

This probe is not scored. Scoring the fix is the job of a separate pre-registered run with grant epochs on (PROTOCOL_4e.md).

## Limits

- **Synthetic, one lab:** the tasks are synthetic (4 tools, 60 tasks per seed), and the harness, oracle and profile come from the same lab.
- **Displacement (N1)** is documented as a boundary: one worker key shared by a worker's tasks lets a compromised runtime make another live task's own call first. Per-task worker keys and runtimes isolate tasks that need it.
- **Shared counters:** use counts are per replica unless the store is shared.
- **Key custody:** the governor key must stay outside the worker; S4 and S6-gov show the cost if it does not.
- **Data arguments:** data-sourced arguments are free within their shape, by design.
- **Code version:** the code under test is an uncommitted profile. Its exact sources are kept apart from this repo, and their hash matches the recorded one.
