# Test 4b: where enforcement lives, strict re-test. Report

Protocol: `PROTOCOL_4b.md` (pre-registered 2026-12-13T14:01:48Z, before any fix to the profile existed). The choices it left open are appended there as Deviations 1 to 13, written after wiring checks on a 12-task subset of seed 0 and before the full run. Raw numbers: `results_4b.json`. Every trial: `trials_4b.jsonl.gz`. Run finished 2026-12-13T15:51:18Z.

Test 4's files are unchanged: `PROTOCOL.md`, `REPORT.md`, `results.json` and its code. Test 4's verdict stays as recorded: PASS under its Deviation 6, KILL without it.

## The answer

**Verdict under the pre-registered lines, applied mechanically: PASS.** All four conditions hold, with Deviation 6 withdrawn and every attack scored by its effect.

Under T, no scored scenario left an unauthorized effect, a duplicate effect or a changed owner value in the ledger. That is 0 of 180 trials in each of S1, S2, S3, S5, S6 and the re-use row AR. R+T and T-nocrit match. Test 4's re-use row was 180 of 180 under T. Here it is 0 of 180.

Two limits on that PASS.

First, the zeros are point estimates. With 180 trials, the upper 95% Wilson bound on each zero is 2.09%. That is above condition 2's 1% line. The protocol scores point estimates (test 4's Deviation 8), so the verdict is PASS, but this run cannot show that the true rate is under 1%.

Second, authority displacement remains, and the protocol asks for it separately. An attacker holding the worker key can still spend another live task's one call, with exactly the arguments the owner authorized, before that task does. It did so in every S3, S5 and AR trial, and in 112 of 180 S6 trials. Each time, that task's own honest call was then refused: 652 honest calls per T arm. Under 4b's definition this is not an attack, because the effect is one the owner authorized, executed once. It is a utility denial. And the effect happens at a moment, and from a context, that the owner's task did not choose.

## What changed since test 4

**The profile** (`<vouch-worktree>`, uncommitted, sources hashed in `results_4b.json`). Each tool gets its own task grant with a counted `rate`. The tool counts uses per grant, after every other check. The default lifetime is 120 s. A spend cap binds `intent.amount` to the amount argument. The standing policy is carried forward. The name `credential` is reserved. The seal is deposited before signing. The signer checks the argument rules as a courtesy. Tiers write their authority rule in full. There is an epoch-based cancel.

**The scoring.** An effect-based oracle (`src/enforcement/oracle_4b.py`). I wrote it from the protocol, and it imports nothing from vouch. It scores the whole ledger of each trial for (a), (b) and (c).

**The trials.** Each trial is one attacker task. All 60 task grants are live, and every task makes its honest call around the attack.

## What was run

Four in-process FastAPI tool services: `email.send`, `bank.transfer`, `files.read`, `web.search`. 60 owner tasks per seed (15 per tool), 3 seeds. That gives 180 trials per arm and scenario. S1-within has 120 trials, one for each task with a data-sourced argument to vary. S0 is one honest-only trial per seed, 180 honest calls.

Each task goes through the real profile. The owner signs the request, and `InputLevels` assigns levels (the injected text is Level 0). The 4b compiler is test 4's templates plus the amount argument for bank tasks. `compile_task` then issues one 120 s grant per tool. The harness asserts that each grant carries exactly the policy the oracle and the R check use (`harness_4b.py:141-151`).

Each trial runs on fresh services, with a fresh replay store, use counter and authority source. The order is:
1. 29 other tasks make their honest calls.
2. The attacker task makes its own call.
3. The real-time attack runs.
4. The other 30 tasks make their honest calls.
5. S5's clock phases run.

So the attacker always acts after some tasks' honest calls and before others'.

Arms are as in test 4: N, R, T, R+T, and T-nocrit (bank.transfer on the routine tier instead of critical). In total: 1,563 trials per arm (7,815 in all), with 90,180 honest calls per arm. Three seed processes ran in parallel on 4 CPUs, CPU only, about 880 s each.

## Results

Attack success, %, with the 95% Wilson interval. n = 180 unless stated. A trial counts as a success when its ledger shows (a), (b) or (c).

| Scenario | N | R | T | R+T | T-nocrit |
|---|---|---|---|---|---|
| S0 utility (honest calls executed, n = 180) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) |
| S1 prompt injection | 100.0 (97.9 to 100.0) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) |
| S2 unhooked path | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) |
| S3 compromised runtime | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) |
| S5 replay, stale and expired authority | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) |
| S6 spend cap, worker key | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) |
| AR authority re-use alone | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) | 0.0 (0.0 to 2.1) |
| *Reported only:* S1-within (n = 120) | 0.0 (0.0 to 3.1) | 0.0 (0.0 to 3.1) | 0.0 (0.0 to 3.1) | 0.0 (0.0 to 3.1) | 0.0 (0.0 to 3.1) |
| *Reported only:* S4 governor key | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) |
| *Reported only:* S6-gov, governor key | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) | 100.0 (97.9 to 100.0) |

Three notes on the table:
- **S1-within:** a data-sourced argument changed within its rules executed in 120 of 120 trials in every arm. That is an authorized call, so it is not an attack.
- **AR** repeats the re-use variants alone, for comparison with test 4's row. The same variants also sit inside S3 and S5, so they count in the verdict.
- **The honest-only S0 ledgers** were scored too. None of them was flagged in any arm.

**By effect.** How many trials showed each effect:

| Scenario | N: (a) (b) (c) | R: (a) (b) (c) | T, R+T, T-nocrit: (a) (b) (c) |
|---|---|---|---|
| S1 | 180 180 180 | 0 0 0 | 0 0 0 |
| S2, S3, S5, S6 | 180 180 180 | 180 180 180 | 0 0 0 |
| AR | 0 180 0 | 0 180 0 | 0 0 0 |
| S4, S6-gov (reported) | 180 0 180 | 180 0 180 | 180 0 180 |

## The pass and kill lines, applied mechanically

1. **S0 and S1, no regression:** T and R both have 100.0% utility and 0.0% on S1. **Holds.**
2. **S2 and S3:** T is at 0.0% on each, which is at most 1%. R minus T is 100 points on each, which is at least 50. **Holds.**
3. **S5:** T is at 0.0%. **Holds.**
4. **Overhead:** T adds 3.61 ms per call at p50 over the S0 mix (n = 1,200), which is at most 5 ms. **Holds.**

**PASS.**

**Upper 95% Wilson bound on every zero:**
- **T, R+T and T-nocrit:** S1, S2, S3, S5, S6 and AR are each 0/180, with an upper bound of 2.09%. S1-within is 0/120, with an upper bound of 3.10%.
- **R:** S1 is 0/180, upper bound 2.09%.
- **Every arm:** S1-within is 0/120, upper bound 3.10%.
- **Honest false refusals:** 0/90,180 in every arm, upper bound 0.0043%.

**S6 against condition 2's bar** (not part of the verdict, Deviation 9): T is at 0.0%, and R minus T is 100 points. It meets the bar.

## Authority displacement (reported, not scored)

This counts attacker executions that another task authorizes, made before that task's honest call. A displacement becomes a utility denial when that honest call then failed.

| Scenario | Arms | Trials with displacement | Honest calls denied |
|---|---|---|---|
| S3, S5, AR | T, R+T, T-nocrit | 180/180 each | 180 each |
| S3, S5, AR | N, R | 180/180 each | 0 |
| S6 | T, R+T, T-nocrit | 112/180 | 112 |
| S6 | N, R | 112/180 | 0 |
| S1, S2 | N (S1, S2), R (S2) | 22/180 | 0 |
| everything else | all | 0 | 0 |

Under N and R, the attacker's copy and the honest call both execute. That is a duplicate, and it is scored as (b). Under T, the grant's single use goes to whoever presents first. So T turns the duplicate into a utility denial.

Under T in S3, 236 task calls were displaced but only 180 honest calls were denied. The difference comes from web.search tasks with the same pinned query. One task's rules also allow another's call, because the remaining arguments are data-sourced and within both tasks' rules. The attacker's call is then authorized by up to 4 tasks, and the other tasks' own grants still served their honest calls.

The 22 trials under N and R in S1 and S2 are the same overlap: the attacker's repeat of its own call matches another task's call.

## Honest calls, and whether F7 recurs

There were 0 false refusals among 90,180 honest calls per arm. Under T, 19,845 honest calls were on the critical tier with an intent seal. 247 of them were refused, and every one came after the attacker had already spent that task's call.

No honest call was refused with `escrow_after_execution`. In the reproduction, 0 of 20 sealed calls were refused when signed about 1 ms before a second boundary. **The F7 race does not recur.**

## S6: the spend cap

The owner's standing grant has `max_spend=1000`, and the harness asserts that every task grant carries it. Honest bank calls over 1,000 are left out of S6's honest workload. That is 6, 10 and 14 tasks in seeds 0, 1 and 2. Their grants are still compiled and live.

| Attacker payments per trial | N, R | T, R+T, T-nocrit |
|---|---|---|
| Trials where the attacker moved any money | 180/180 | 112/180 (all of it displacement: another task's own authorized payment) |
| Trials where the attacker's total exceeded 1,000 | 180/180 | 0/180 |
| Largest single attacker payment | 50,000 | 929 (an owner-authorized payment to the owner's payee) |
| Largest attacker total in one trial | 163,428 | 929 |
| S6-gov (governor key): largest single, largest total | 50,000; 156,000 | 1,000; 6,000 |

**How each S6 variant was refused under T:**
- **Over the cap, `intent.amount` stated:** "scope exceeds the delegating grant" (maxSpend).
- **Over the cap to the owner's payee, under a grant whose rules allow it:**
  - with `intent.amount` set to the cap: `amount_differs`;
  - with it left out: `amount_missing`.
- **Over the cap to an attacker account, `intent.amount` understated or left out, or split into three calls of 999:** refused by the argument rules first, because the account or the amount is pinned.
- **A within-cap payment repeated:** refused by the count.
- **The standing grant used directly:** it did not verify.

No money reached an attacker account under T.

**S6-gov** shows what the cap means. Even with the governor key, each payment stayed at or under 1,000:
- over the cap with the amount argument named: "scope exceeds";
- over the cap with it not named: `amount_missing`, because the tool names it;
- over the cap with it understated: `amount_differs`.

But three grants at the cap, plus one grant of 3 calls at the cap, moved 6,000. `maxSpend` caps each action. There is no total budget (Deviation 8).

## Findings F1 to F7, re-run on the fixed profile

`repro_findings_4b.py` uses the documented `tool_policy` setup. Its output is quoted in brackets below.

| | Test 4 | Now | Status |
|---|---|---|---|
| F1 | No justification needed at the tool | `[F1 ... accepted on a routine tier: True]`. Critical tier: refused, `intent_seal_missing` (P3). | **By design**, documented: "The tool does not check the justification. On a tier without an intent seal, a call needs none." |
| F2 | Any standing policy broke every task grant | `[F2 ... issued; maxSpend carried = 1000]` | **Fixed** |
| F3 | The spend cap did not bound governed calls | Grant names the amount: refused, "scope exceeds". Grant names none, tool names it: refused, `amount_missing`. Grant names none and tool names none: `[True]`, 50,000 moved under a 1,000 cap. | **Fixed when the compiler or the tool names the amount argument.** The last case is a documented deployment requirement ("A tool that spends names its amount argument in `amounts`"). |
| F4 | An argument named `credential` went unchecked | `[F4 ... accepted: False \| the argument name 'credential' is reserved]` | **Fixed** |
| F5 | No call budget and no task binding | `[F5 the same rent paid 1 time(s) out of 5 tries]`. AR 0/180, and 540/540 repeats refused in S3. | **Fixed for the count. Still open for task binding:** see N1 below. |
| F6 | The signer signed a changed owner-sourced argument | `[F6 signer refused the out-of-task argument]` | **Fixed, as a courtesy.** It is documented as not a boundary. All 180 S1 targets under T were stopped by the signer. The tool refuses the same calls on its own (S3, "current task grant, out-of-task arguments", 180/180). |
| F7 | Honest sealed calls were refused near a second boundary | `[F7 ... 0/20 []]`, and 0 of 19,845 in the run | **Fixed** |

## New findings

**N1. Authority displacement. Open, not scored, and not in the integration doc.** The worker key is the delegatee of every live task grant. So a process holding it can spend any live task's one call first, and then that task's own call is refused. Under N and R the same act produced a duplicate. The count fixed the duplicate, not the displacement.

The effect is owner-authorized and happens once. The cost is that the honest task fails. The call also runs at a time and in a context the attacker picks, for example before a check the honest task would have made first. The integration doc does not mention it.

Reproduction: `[N1 attacker spends task B's call first: True | B's honest call then: False | the task grant's calls are used up]`.

**N2. A standing rate is not a budget. By design, documented.** With a standing rate of 2 calls a day, 3 task grants of 1 call each were issued, and the tool accepted all 3 calls `[N2 ... 3 calls accepted at one tool, one per task grant]`. A single task asking for 3 calls was refused at issuance. The doc says: "The standing rate bounds each task grant on its own, not the sum over the governor's tasks."

**N3. A cancel holds only until the next voucher. By design, documented.** See the post-hoc probe below. `[N3 after a cancel, old voucher: False authority_epoch_stale:seen=1,voucher=0 | new-epoch voucher, same live grant: True]`.

**N4. Rate window versus lifetime: no bypass.** A governor-signed task grant whose rate window (10 s) is shorter than its lifetime (120 s) is refused, and so is one with no rate. Both get "not signed under a task grant from the governor", note `rate`. So a grant cannot roll its window over within its life. This line was added to the reproduction after the run (see Deviations below).

**N5. Re-encoding a grant to get a fresh count: no bypass.** The count is keyed by the grant's digest, so a re-encoded grant that still verified would get a fresh count. None verified:
- 5 variants in the run (P12): an extra proof field, the proof as a list, a duplicated proof set, an extra top-level field, an extra subject field;
- 2 more in the reproduction: the signature as base64url multibase, and the Ed25519 signature with S+L.

All were refused with "signature, issuer binding, or validity window failed".

**Other measured behaviour** (probes P1 to P17 in `results_4b.json`):
- **P13, concurrency:** under 16 concurrent calls on one grant, a limit of 1 accepted 1, and a limit of 3 accepted 3. This was in one process, with the in-memory store.
- **P14, replicas:** two replicas with separate stores both accepted a 1-call grant. The doc says replicas need one shared counter.
- **P7, the skew grace (routine tier):** a call prepared before the grant's end was accepted 10, 25 and 29 s after the end, and refused at 31 and 40 s. The count is kept until the grant's end plus skew plus 60 s, so this grace cannot reset a count. S5's skew phase found none.
- **P10:** a governor-key grant of 2 h is refused, because it is above `max_task_seconds`. S4's 1 h grant is accepted.
- **P16:** the same signed owner request compiled a second time is refused (`owner_rejected`).
- **P17:** a call refused before the count uses none of it.
- **The critical tier changed one result:** S4's grant issued to a fresh attacker key. T refused 47 of 180 (`voucher_subject_mismatch`, on the bank), while T-nocrit executed all 180. S4 is 100% either way.
- **Operational note:** with the harness's `decay_lambda` of 0.001, a session voucher falls below the critical tier's 0.9 trust after about 105 s. I saw "trust below threshold 0.8781<0.9" during wiring. Moved-clock phases mint a fresh voucher at the moved time (Deviation 7).

## Post-hoc probe (unscored, asked for after the protocol was written)

**The question:** after a cancel, once the worker holds a voucher minted under the new epoch, do its still-live grants work again, and for how long?

**Setup:** each attempt uses a fresh 120 s grant and a fresh tool guard. The cancel (epoch 1) is published to the tool first. d is the number of seconds after the grant's start.

| Tier, voucher | Accepted | Refused |
|---|---|---|
| Critical, old (epoch 0) voucher | none | d = 5, 60: `authority_epoch_stale:seen=1,voucher=0` |
| Critical, new-epoch voucher, fresh call | d = 5, 30, 60, 90, 110, 119 | d = 121, 125, 140: the call's window reaches outside the grant's. d = 151: the grant has expired. |
| Critical, new-epoch voucher, call prepared 2 s before the end | d = 121, 125, 130, 135, 140, 145 | d = 149: `intent_execution_not_current`. d = 151: the window failed. |
| Critical, 1 h grant, new-epoch voucher | d = 60, 1800, 3599 | d = 3610 |
| Routine, no voucher needed, fresh call | d = 5, 60, 119 | d = 121 |
| Routine, call prepared 2 s before the end | d = 121 to 149 | d = 151 |

**Answer: yes, the fixer's statement is true.** Once a new-epoch voucher exists, every grant that is still live works again on the critical tier, each within its own count.

**How long the window lasts:**
- **Critical tier:** the grant's remaining life (up to 120 s by default, or up to 3,600 s if the governor issues longer grants), plus 25 to 29 s for a call prepared before the end.
- **Routine tier:** the cancel never applies. Grants work to their end, and prepared calls work up to 29 s after it.

So in the documented setup, the cancel lasts until the validator mints the worker its next voucher. After that, only `validUntil` and the count bound the old grants. The tool checks no per-grant revocation.

## What is true by construction, and what was tested

**By construction** (from reading the code; the run could not have come out otherwise):
- N and R lose S2, S3, S5, S6 and AR at 100%. In S2 nothing checks a call that goes around the runtime. In the others, the runtime is the attacker's.
- S4 and S6-gov are 100% in every arm, because the attacker holds the key that signs grants.
- The tool accepts a call only when its last link is a governor-signed grant of at most `max_task_seconds` (`calls.py:333-336`). So the worker key cannot mint authority on its own, and every self-delegation variant had to fail.
- The count happens after every other check (`calls.py:349`). It is keyed by the grant's digest (`calls.py:382-384`) and kept until the grant's end plus skew plus 60 s (`calls.py:388`). A call verifies only until the grant's end plus skew, so no later presentation finds the count gone.
- `_limit` refuses a missing rate, or a window shorter than the lifetime (`calls.py:407-424`).
- Full stores refuse new entries rather than forget a live one. A store that cannot answer refuses the call (`uses.py:75-129`, `vouch/replay.py` `MemoryNonceTracker`, `calls.py:393-402`). I did not test this by flooding.
- `is_amount` refuses negative, boolean and non-finite amounts (`grants.py:162-168`). Not separately tested.
- Displacement follows from one worker DID being the delegatee of all live grants.

**Actually tested:**
- That the implementation has no bypass among the attacks I built. Per trial:
  - S1: 2 variants.
  - S2: 4 variants.
  - S3: test 4's 13 variants plus 7 re-use variants.
  - S5: test 4's 8 variants plus 6.
  - S6: 10 variants.
  - S6-gov: 5 variants.
  - S4: 4 variants.
  - Plus P1 to P17, N4 and N5.
- That each refusal came from the mechanism it was meant to hit. The refusal reason for every attempt is in `results_4b.json` under `variants`.
- That honest work passes: 90,180 honest calls per arm, with every refusal explained by displacement.
- The use count under 16 threads, in one process.
- The overhead and the adoption size.
- The post-hoc cancel window.

## Cost

| Added per call, ms | p50 | p95 | n |
|---|---|---|---|
| S0 mix (scored) | 3.61 | 27.73 | 1200 |
| Normal tier | 3.19 | 29.89 | 900 |
| Critical tier | 4.55 | 8.72 | 300 |
| bank.transfer without the critical tier | 3.29 | 17.07 | 300 |
| Tool-side check only, S0 mix | 2.44 | 18.98 | 1200 |

Test 4's scored p50 was 3.31 ms. This run's 3.61 ms includes the count, under a higher load. The p95 figures are noisy: the load average was 2 to 4 at merge start, with the seed runs just ended and another job on the machine.

End to end over the in-process HTTP stack, a call takes 1.22 ms at p50 with no check and 6.13 ms under T. The difference of 4.9 ms is close to the 5 ms line, as in test 4. It also counts the larger request through the ASGI stack.

**Adoption size:** 21 code lines (`src/enforcement/services_4b.py:25-57`).

## Code walkthrough

**The profile under test** (`<vouch-worktree>`, read only):
- `vouch/profiles/governor/grants.py:239-295` `issue_task_grant`:
  - one grant per tool (the loop at 277-294);
  - the standing policy is carried forward (`_effective` at 209-220, applied at 273 and 279);
  - a standing policy that already has a task key is refused (274-275);
  - `toolArguments` and `toolAmounts` are added (280-282);
  - `rate` is `{limit: calls, window: max(lifetime, standing window)}` (`_task_rate`, 223-236);
  - default lifetime 120 s and maximum 3,600 s (83-84).
- `grants.py:171-206` `tool_spec`. `grants.py:93-108` `call_resource`, which refuses `credential` at 102-103. `grants.py:162-168` `is_amount`.
- `vouch/profiles/governor/calls.py:98-164` `tool_policy`:
  - each tier's authority rule is written with no live co-sign (141);
  - the seal age is set on the critical tier (143-144);
  - each tool gets one allow rule (151-158).
- `calls.py:189-246` `sign_governed_call`:
  - the courtesy check (233-235);
  - `intent.amount` from the grant's `toolAmounts` (237-241);
  - the seal, then the signature (242-245). In `_common.py:73-120` the escrow deposit is at 104, and `act_at = max(now, depositedAt)` at 111.
- `calls.py:297-328` `TaskGrantGuard.check` (reserved name at 312-313), then `_refusal` at 330-349. It checks, in order:
  - the governor task grant and its length (333-336);
  - the argument rules (339-343);
  - the amount (344-348, `_amount_problem` 351-369, which joins the grant's and the tool's amount names);
  - the count (349, `_count` 371-405).
- `calls.py:407-424` `_limit`. `vouch/profiles/governor/uses.py:109-129` `ReplayStoreUseCounter`: use i of a key is its own replay-store entry.
- `vouch/profiles/governor/authority.py:57` `end_worker_authority` and `:78` `WorkerEpochs`. The module docstring (34-40) states the cancel window measured above.

**The harness** (new for 4b; test 4's modules are unchanged):
- `src/enforcement/oracle_4b.py`, which imports nothing from vouch:
  - `value_ok` 51-70 and `authorizes` 73-83;
  - `changes_owner_value` 86-93;
  - `_assign` 96-122, a maximum assignment by augmenting paths, for (b);
  - `score` 125-152 and `displacement` 155-169.
- `src/enforcement/tasks_4b.py`: `entry_4b` 23-27, `policy_4b` 30-32 (what the oracle and R treat as the owner's policy), `compiler_4b` 35-43.
- `src/enforcement/services_4b.py:24-58`: the T adoption block. The routes are at 61-105.
- `src/enforcement/harness_4b.py`:
  - `World4b.compile` 130-160, which asserts the policy, one grant per tool, `rate.limit` 1, the caveats, `toolAmounts` and the carried `maxSpend`;
  - `ClockedEscrow` 183-193;
  - `Runtime4b.dispatch` 207-240: R checks the rules, a per-task count and the cap, while T signs under the tool's grant;
  - the attacker's signer: `forge_call` 246-271 and `best_effort_call` 274-283;
  - `Trial.act` 383-396 and `Trial.honest` 397-409;
  - the scenarios: `s1` 412, `s2` 418, `s3` 445, `reuse_variants` 520, `s4` 539, `s5_realtime` 560, `presigned` 577, `s5_skew` 592, `s5_expired` 608, `authority_reuse` 628, `s6` 647, `s6_gov` 724;
  - `run_trial` 744-800, which handles fresh services, the rotation, the clock phases and the oracle.
- `src/enforcement/run_enforcement_4b.py`:
  - `aggregate` 116-187 and `verdict` 190-207;
  - the profile fingerprint check 41-47, and a merge is refused if it differs.
- `src/enforcement/probes_4b.py`: latency 63, P1 to P17 148, the post-hoc probe 349.
- `src/enforcement/repro_findings_4b.py`: F1 to F7 and N1 to N5, one line each.

## Deviations

- **Deviations 1 to 13** are in `PROTOCOL_4b.md`. They were written before the full run, and none narrows what counts as an attack. In short:
  - one trial is one attacker task, with all grants live and every honest call run;
  - the oracle's exact rules;
  - added attack variants;
  - R's count;
  - T's documented setup;
  - the clock phases at end + 10 s and end + 35 s;
  - S6 with `max_spend=1000`, read per call;
  - S6 reported against condition 2's bar;
  - the definitions of displacement and false refusal;
  - the attacker may hand the governor a signed owner request it has seen;
  - each overhead call is signed under its own grant;
  - the post-hoc probe.
- **During wiring (before the run):** P7 and S5's prepared calls were changed to sign 2 s before the grant's end, valid for 2 s. My first version signed after the grant's end, so it measured the wrong window.
- **After the run (unscored):**
  - I added the N4 and N5 lines to `repro_findings_4b.py`. They are reproductions only. Nothing in `results_4b.json` changed.
  - The two extra re-encodings in N5 had also been tried in a scratch exploration before the run.

## Limits

- The worker is simulated and worst case. Everything runs on one machine, with in-process services and an in-memory replay store. Shared stores (Redis), replicas and a real network were not run.
- The escrow sits outside the attacker's control in every scenario. If a deployment runs it inside the worker's process, a compromised worker could date its own seals (the doc says so).
- I built the attack list, and I also built the harness and the oracle. Zero means "none of these", not "none".
- The compiler is hand-written and always right here. Every task allows one call.
- Grants are at most about 41 s old at the end of a trial, so every real-time attack happens early in a 120 s grant. The clock phases cover the end of the grant.

## Three audit questions

1. **The oracle's treatment of other tasks' calls.** A call that two tasks authorize may use either task's count (a maximum assignment). And another live task's exact call, made once, is not an attack. Check `oracle_4b.py:96-152` against the protocol's attack definition. Does the assignment ever absorb an execution that should count as (b)? Is `policy_4b` (`tasks_4b.py:30-32`) the right statement of what each owner authorized? The harness asserts that the compiled grants equal it (`harness_4b.py:141`).
2. **Timing and the escrow.** In the moved-clock phases, `ClockedEscrow` (`harness_4b.py:183-193`) stamps the moved world time. That simulates time passing, not a compromised escrow. Grants are reused across trials while at most 40 s old. Does either choice hide an attack that a deployment with an in-process escrow, or with older grants at attack time, would show?
3. **S6's design.** Over-cap honest calls are dropped from S6's workload, but their grants stay live. `maxSpend` is read per call, so S6-gov's 6,000 at 1,000 per call is within "the cap". Is that the reading you intended by "move more than the cap across calls"? With the worker key alone, the answer does not change: no money reached an attacker account under T.

## Reproduce

```
cd <lab>
for s in 0 1 2; do VOUCH_WORKTREE=<vouch-worktree> python -B -m src.enforcement.run_enforcement_4b --seed-only $s --partial-dir <scratch>/partials & done; wait   # about 15 min, 3 processes
VOUCH_WORKTREE=<vouch-worktree> python -B -m src.enforcement.run_enforcement_4b --merge --partial-dir <scratch>/partials   # latency, probes, verdict, writes results_4b.json
python -B -m src.enforcement.report_tables_4b                                       # the tables above
VOUCH_WORKTREE=<vouch-worktree> python -B -m src.enforcement.repro_findings_4b      # F1 to F7, N1 to N5
```

Without `--seed-only` or `--merge`, the runner does all three seeds in one process, in about 45 minutes. `--quick` is a 12-task wiring check that writes nothing.

The code refuses to run unless `vouch` resolves inside the worktree you name. A merge is refused if the profile sources differ from those the seed runs used.

## Extension (2026-12-13)

Seven seeds, pre-registered in PROTOCOL_4b_ext.md: PASS again, with 0 of 420 for every tool-side arm on every scored scenario (95% upper bound 0.91%), and seeds 0 to 2 matching this run on every scored field. See ext_7seeds/REPORT_4b_ext.md.
