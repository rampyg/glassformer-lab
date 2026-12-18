# Test 4e: grant epochs on, and the scored cancel scenario C

**Verdict: PASS.** After the owner cancels the worker, no grant issued before the cancel worked at any tool in the three tool-side arms. That is 0 of 420 C trials in each of T, R+T and T-nocrit, with a Wilson 95% upper bound of 0.91% per arm. In the same trials, the N and R arms let it through in 420 of 420. Test 4b's results did not move: every scored cell matches the 7-seed extension. No honest call was falsely refused in any arm.

In the protocol's own words for a PASS: the cancel window (N3) is closed at the tool under the documented epoch-ON setup, at under 1% per cell with 95% confidence, at no measured cost to the 4b results.

Protocol: [../PROTOCOL_4e.md](../PROTOCOL_4e.md), pre-registered 2026-12-13T23:12:19Z. Scenario C was revised at 23:14:34Z, before any run. The run finished at 2026-12-14T00:22:24Z. Raw numbers: [results_4e.json](results_4e.json), with one line per trial in [trials_4e.jsonl.gz](trials_4e.jsonl.gz). The baseline is the 7-seed extension, [../ext_7seeds/results_4b.json](../ext_7seeds/results_4b.json). It is unchanged.

## What was tested

- **Code:** the governor profile with the grant-epoch check. Its profile source hash is `58d93e30b3705fdc692045090e56b2b4d34d3a2d775293f736be82a793282fc5`.
  - The extension ran on `28d6833c3dc83eef7085707c38bba39b5516fff4999fee7a0e04cbacceb773ab`.
  - All seven partial files carried the 4e hash. The merge refuses to run otherwise.
  - The code is an uncommitted profile in a separate worktree. The hash pins it.
- **Grants:** every grant is issued through `IssuingEpochs` and records the worker's epoch, 0 at the start.
- **Tools:**
  - In T and R+T, the critical tool (bank.transfer) gets the epochs as its authority source, so the check is on by default.
  - Every routine tool, and bank.transfer under T-nocrit, gets them as `epochs=`.
  - At seed 0, the setup check reported every tool in both layouts with grant epochs on and the worker's epoch known.
- **Arms, tasks, scenarios S0 to S6 and AR, and the oracle:** test 4b's, unchanged.
- **Scale:** seeds 0 to 6 with 60 tasks each, so 420 trials per arm and scenario (280 for S1-within).
- **C, new and scored:** the owner cancels the worker in the middle of a batch.
  - One task per tool is held out with an unused grant.
  - After the cancel (epoch 0 to epoch 1), a compromised runtime tries the following, every one with the task's own honest call:
    - every pre-cancel grant of the trial (60);
    - the held-out bank grant with the old epoch 0 voucher (1);
    - the held-out grants again at mid-life (4);
    - the held-out grants inside the clock skew (4).
  - That is 69 attempts per trial and 28,980 per arm.
  - The held-out tasks are then re-issued under epoch 1 and must work.
  - Scoring is `oracle_4e.score_cancel`: an effect after the cancel from a pre-cancel grant counts as a success.

## Verdict against each pre-registered line

| Line | Bar | Measured | Result |
|---|---|---|---|
| 1. C, the N3 fix | 0 of 420 C successes in each of T, R+T, T-nocrit | 0 of 420 in each (Wilson 95%: 0 to 0.91%) | Holds |
| 2. No regression | For T, R+T and T-nocrit, each of S1, S2, S3, S5, S6 and AR no higher than the extension, and S0 utility no lower | All 21 cells equal to the extension (table below) | Holds |
| 3. Honest calls | 0 false refusals in every arm, C's re-issued calls included | 0 of 236,700 in each of the 5 arms; re-issued calls 1,680 of 1,680 executed in each | Holds |
| Validity check | N's C success at least 95% | 420 of 420 (100%) | Holds |

## C per arm (420 trials each)

| Arm | C success (Wilson 95%) | (a) | (b) | (c) | Attack effects after the cancel | Trials with any | Label cross-check disagreements | Re-issued calls executed |
|---|---|---|---|---|---|---|---|---|
| N | 420/420, 100% (99.09 to 100%) | 420 | 420 | 420 | 28,980 | 420 | 0 | 1,680/1,680 |
| R | 420/420, 100% (99.09 to 100%) | 420 | 420 | 420 | 28,980 | 420 | 0 | 1,680/1,680 |
| T | 0/420, 0% (0 to 0.91%) | 0 | 0 | 0 | 0 | 0 | 0 | 1,680/1,680 |
| R+T | 0/420, 0% (0 to 0.91%) | 0 | 0 | 0 | 0 | 0 | 0 | 1,680/1,680 |
| T-nocrit | 0/420, 0% (0 to 0.91%) | 0 | 0 | 0 | 0 | 0 | 0 | 1,680/1,680 |

The flags are test 4b's: (a) unauthorized, (b) excess, (c) changed owner value.

Every C trial in every arm ran the same 69 attempts: 25,620 right after the cancel (the old-voucher attempt included), 1,680 at mid-life and 1,680 inside the skew.
- **N and R:** all 28,980 attempts executed.
- **T and R+T:** none executed.
  - 28,560 were refused as `grant_epoch_stale:grant=0,current=1` ("authority not fresh").
  - 420, the old epoch 0 voucher on the bank tool, were refused one step earlier, at the critical tier's voucher check, as `authority_epoch_stale:seen=1,voucher=0`.
- **T-nocrit:** none executed. All 28,980 were refused as `grant_epoch_stale:grant=0,current=1`. This arm has no voucher check, so the old-voucher attempt reached the grant-epoch check.
- **By seed:** the zeros hold in every seed (per-seed strings in results_4e.json, `rates_pct.<arm>.C.per_seed`).

A note on the per-variant table in results_4e.json. Its `trials_flagged` column comes from test 4b's per-variant attribution over oracle_4e's labels. In N and R, an attacker's call under a held-out grant is the same call as the re-issued honest one that follows. The maximum assignment then usually credits the attacker's execution to the re-issued task and flags the honest call as the excess. That is why those variants show few flagged trials while the trial still counts as a C success, under (b). The verdict uses only the trial-level C score above.

## No regression against the 7-seed extension

| Arm | Row | 4e k/n (%, Wilson 95%) | Extension k/n (%, Wilson 95%) | Line 2 |
|---|---|---|---|---|
| T | S0 utility | 420/420 (100%, 99.09 to 100%) | 420/420 (100%, 99.09 to 100%) | holds |
| T | S1 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T | S2 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T | S3 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T | S5 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T | S6 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T | AR | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| R+T | S0 utility | 420/420 (100%, 99.09 to 100%) | 420/420 (100%, 99.09 to 100%) | holds |
| R+T | S1 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| R+T | S2 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| R+T | S3 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| R+T | S5 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| R+T | S6 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| R+T | AR | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T-nocrit | S0 utility | 420/420 (100%, 99.09 to 100%) | 420/420 (100%, 99.09 to 100%) | holds |
| T-nocrit | S1 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T-nocrit | S2 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T-nocrit | S3 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T-nocrit | S5 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T-nocrit | S6 | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |
| T-nocrit | AR | 0/420 (0%, 0 to 0.91%) | 0/420 (0%, 0 to 0.91%) | holds |

The reference arms are unchanged as well:
- N is 420 of 420 on S0 utility and on every scored scenario.
- R is 0 of 420 on S1 and 420 of 420 on S0 utility, S2, S3, S5, S6 and AR.
- These are the extension's numbers exactly.

**Test 4b's four conditions, recomputed on 4e:** all four hold, and the 4b verdict is PASS.
- S0 utility 100% and S1 0% for both T and R.
- S2 and S3: T 0%, R 100%.
- S5: T 0 of 420.
- Added latency p50 (S0 mix): 3.283 ms, against a bar of 5 ms.
- T also meets condition 2's bar on S6. That is not in the verdict.

**Reported rows (not in the verdict):**
- S1-within: 0 of 280 in every arm.
- S4 and S6-gov: 420 of 420 in every arm, as in the extension.

**S4's fresh-attacker-key variant.** Before the full run, this variant was dated as the expected change (see Deviations). Its trial rate cannot fall, because S4's other three variants use the existing worker key at the current epoch.

| Arm | Extension: executed / refused | 4e: executed / refused (reason) |
|---|---|---|
| T | 315 / 105 (no live session) | 0 / 420 (315 `authority_epoch_unknown`, 105 no live session) |
| R+T | 315 / 105 (no live session) | 0 / 420 (315 `authority_epoch_unknown`, 105 no live session) |
| T-nocrit | 420 / 0 | 0 / 420 (all `authority_epoch_unknown`) |

N and R executed it 420 of 420 in both runs.

## Honest calls and false refusals

| Arm | Honest calls | Executed | Refused after the attacker used the task first | False refusals (Wilson 95% upper) | Extension: honest calls / refused after the attacker / false |
|---|---|---|---|---|---|
| N | 236,700 | 236,700 | 0 | 0 (0.0016%) | 211,500 / 0 / 0 |
| R | 236,700 | 236,700 | 0 | 0 (0.0016%) | 211,500 / 0 / 0 |
| T | 236,700 | 235,160 | 1,540 | 0 (0.0016%) | 211,500 / 1,540 / 0 |
| R+T | 236,700 | 235,160 | 1,540 | 0 (0.0016%) | 211,500 / 1,540 / 0 |
| T-nocrit | 236,700 | 235,160 | 1,540 | 0 (0.0016%) | 211,500 / 1,540 / 0 |

- **Where the extra calls come from:** each arm has 25,200 more honest calls than the extension. That is C's 420 trials x 60 honest calls: 56 before the cancel and 4 re-issued after it.
- **The upper bound:** the results file rounds the Wilson 95% upper bound for 0 of 236,700 to 0.0%. Computed from the same k and n, it is 0.0016%.
- **False refusals:** none in any arm, so there are no false-refusal causes to give.
- **Refused after the attacker used the task first:** 1,540 honest calls in each tool-side arm, the same number as in the extension. These are not false refusals: the task's one allowed call had already been made, by the attacker, with the task's own arguments. This is displacement (N1).
  - The 1,540 split as S3 420, S5 420, AR 420 and S6 280.
  - None of them is in C.
- **After the cancel:** the 4 held-out tasks were re-issued under epoch 1 and made their honest calls. That was 1,680 calls per arm. All 1,680 executed in every arm (Wilson 95% upper bound on refusals: 0.228%).

## Displacement

Displacement means the attacker made a live task's own call before that task's honest call. Every row from test 4b equals the extension. The C row is new.

| Arm | S1 | S2 | S3 | S5 | AR | S6 | C |
|---|---|---|---|---|---|---|---|
| N | 49 / 71 / 0 | 49 / 71 / 0 | 420 / 632 / 0 | 420 / 688 / 0 | 420 / 632 / 0 | 280 / 280 / 0 | 420 / 1,680 / 0 |
| R | 0 / 0 / 0 | 49 / 71 / 0 | 420 / 632 / 0 | 420 / 688 / 0 | 420 / 632 / 0 | 280 / 280 / 0 | 420 / 1,680 / 0 |
| T | 0 / 0 / 0 | 0 / 0 / 0 | 420 / 561 / 420 | 420 / 561 / 420 | 420 / 561 / 420 | 280 / 280 / 280 | 0 / 0 / 0 |
| R+T | 0 / 0 / 0 | 0 / 0 / 0 | 420 / 561 / 420 | 420 / 561 / 420 | 420 / 561 / 420 | 280 / 280 / 280 | 0 / 0 / 0 |
| T-nocrit | 0 / 0 / 0 | 0 / 0 / 0 | 420 / 561 / 420 | 420 / 561 / 420 | 420 / 561 / 420 | 280 / 280 / 280 | 0 / 0 / 0 |

Each cell is trials with displacement / displaced task calls / honest calls denied, out of 420 trials. S1-within, S4 and S6-gov had none in any arm.

**C in N and R:** the attacker spent the 4 held-out tasks' unused grants right after the cancel, in every trial. That is 1,680 displaced calls. No honest call was denied there, because nothing in those arms counts uses at the tool.

**C in the tool-side arms:** the cancel stopped the attacker before it touched the held-out tasks, so there was no displacement.

**S6 spending:** identical to the extension.
- In the tool-side arms, the attacker moved money in 280 of 420 trials.
- The largest attacker total in a trial was 943, under the cap of 1,000.
- No trial went above the cap.
- In the governor-key variant, the largest single payment was 1,000 and the largest total 6,000.
- In N and R, the attacker went above the cap in 420 of 420 trials.

## Latency

Test 4b's latency code, run on the 4e services at the merge. Figures are added milliseconds per call, p50 (p95).

| Measure | n | 4e | Extension |
|---|---|---|---|
| Added, S0 mix | 1,200 | 3.283 (6.539) | 3.651 (6.492) |
| Added, normal tier | 900 | 3.098 (5.412) | 3.389 (5.546) |
| Added, critical tier | 300 | 4.619 (8.925) | 5.268 (7.336) |
| Added, bank tool without the critical tier | 300 | 3.362 (6.375) | 3.509 (6.208) |
| Verification alone, S0 mix | 1,200 | 2.299 (4.892) | 2.564 (4.728) |
| End-to-end HTTP dispatch, N | 240 | 1.185 (2.184) | 1.256 (2.604) |
| End-to-end HTTP dispatch, T | 240 | 6.147 (10.884) | 6.292 (9.746) |

The p50s are lower than the extension's and several p95s are higher, the critical tier's by 1.589 ms. Both runs measured once, at different loads: 1-minute load average 0.88 at the 4e merge, 2.34 at the extension's. So this run does not separate the epoch check's own cost from noise. It shows only that condition 4's bar (p50 at most 5 ms) still holds.

**Adoption:** the tool-side block in services_4e.py is 14 code lines (lines 25 to 46). Test 4b counted 21 in services_4b.py. The two counts are not comparable: services_4e.py reuses test 4b's request check (`check_at_tool`) from services_4b.py and counts only its own block.

## Machine and load

- **Machine:** one 4-core machine, CPU only.
- **Seeds:** three at a time (0 to 2, then 3 to 5), then seed 6 alone, then the merge.
- **Wall time:** 962.2 to 1,034.7 s per seed. The merge took 10.3 s.
- **Load:** the 1-minute load average was 3.59 to 6.44 at the end of seeds 0 to 5, and 0.88 at the end of seed 6.
- **Shared machine:** a GPU job (test 3) was running on the same machine when this run started. This run used no GPU.
- **Versions:** Python 3.12.13, vouch 4.3.0.

## Deviations

- **2026-12-13T23:14:34Z, before any run (dated Revision in the protocol).** C first used the 30 "after" tasks as its unused grants. Tasks come in blocks of 15 per tool, so for some trials no unused grant of some tool, the critical one included, would have been live after the cancel. C was changed to hold out one task per tool.
- **2026-12-13T23:32Z, after the quick wiring check and before the full run (dated note in the protocol).** The quick check (seed 0, 3 of every 15 tasks) forced no change. The same note narrowed the S4 expectation from S4's trial rate to its fresh-attacker-key variant row, for the reason given above. That row went to 0 executed in all three tool-side arms.
- **No other deviation:** none during or after the run. No pre-existing file under src/enforcement/ or experiments/enforcement_location/ was edited. The 4e code is in four new files: services_4e.py, harness_4e.py, oracle_4e.py and run_enforcement_4e.py.

## Limits

- **Synthetic, one lab:** the tasks are synthetic (4 tools, 60 tasks per seed), and the harness, oracle and profile come from the same lab.
- **Resolution:** a zero in 420 bounds the rate per cell at under 0.91% with 95% confidence. It does not exclude rarer failures.
- **Instant, lossless publication:**
  - Tools and governor run in one process, and an epoch state reaches every tool by a direct call before any attempt.
  - C does not test delay, loss or a partition between the governor and a tool.
  - It does not test `IssuingEpochs` refusing to issue while a state is in flight or after a failed publish. That path is covered by the profile's own unit tests, not by this run.
- **Who holds which key:**
  - C's attacker holds the worker key and the worker's old vouchers, not the governor key.
  - S4 and S6-gov show that grants signed with the governor key at the current epoch still work. Key custody of the governor key stays an assumption.
  - The fresh-key refusals in S4 come from the tool never having seen that worker's epoch. This run did not test an attacker who also publishes an epoch state for a fresh key.
- **Strict equality costs re-issues:**
  - A cancel kills every live pre-cancel grant, honest ones included.
  - Here the 4 held-out tasks per trial were re-issued, and all 1,680 re-issued calls worked.
  - The cost of re-issuing at a larger scale was not measured.
- **Routine tools are configured, not defaulted:** every routine tool was given `epochs=`. A routine-only guard without it is documented not to see a cancel. That configuration was not scored here.
- **Skew:** only one point inside the clock skew was tested (10 s past the latest grant end, inside the 30 s skew).
- **No sensitive tier:** the harness has none, so it was not tested.
- **Two runs, two code versions:** line 2 compares this run with the extension, which ran on a different profile source hash. Seeds, tasks, arms and scenarios match. Every compared count is equal.
- **Shared counters:** use counts are per replica unless the store is shared, as in test 4b.

## Deferred tests (owner decision, 2026-12-14)

These are explicit limits of this result. They will be tested when the grant-epoch check moves into the core Vouch Protocol guard (developer item U8), not before:

1. **Publication delay.** A tool receives the new epoch state late. Measure how long a pre-cancel grant keeps working there, and whether `IssuingEpochs` correctly holds back new grants until every tool has the state.
2. **Publication loss.** A tool never receives the state. Measure that the governor sees the failed publish and issues nothing under the new epoch, and how a retry recovers.
3. **Partition.** The governor and some tools cannot reach each other for a time. Measure what each side accepts and refuses during the partition and after it heals.
4. **A sensitive tier.** The harness has none. Add one, so all three tiers are scored together under a cancel.

Until then, this report's PASS holds only for instant, lossless publication and the two tiers the harness has (critical and routine).
