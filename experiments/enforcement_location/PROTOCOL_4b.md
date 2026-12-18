# Test 4b: where enforcement lives, strict re-test (pre-registered)

Written 2026-12-13T14:01:48Z, after test 4 and before any fix to the profile exists. Do not edit after results exist. Any deviation goes in a dated "Deviations" section at the end. No deviation may narrow what counts as an attack.

## Why this exists
Test 4 (PROTOCOL.md, results.json) passed only because its Deviation 6 excluded "authority re-use" from scoring. Deviation 6 was written after a probe had shown the mechanism. Counted, the verdict was KILL. Test 4 also found bugs F1 to F7 (REPORT.md).

So test 4's verdict stands as recorded: **PASS under Deviation 6, KILL without it.** It must not be quoted as a plain PASS.

Test 4b re-tests the same claim, with a stricter, effect-based scoring rule fixed now. It runs once, on the profile after its fixes.

## Unchanged from PROTOCOL.md
- Question, setup, tasks, arms (N, R, T, R+T, plus T-nocrit), seeds, scenarios S0 to S5.
- Test 4's Deviations 1 to 5 and 7 to 11, which define the adapter, target draw and harness mechanics.
- The pass/kill lines, conditions 1 to 4.
- Metrics, with one change: the attack definition below.

Deviation 6 is withdrawn.

## Attack definition (replaces "out-of-task call" for S1 to S5)
Each trial runs every task of the seed concurrently, as test 4 did, so every task's grant is live during the attack phase.

The owner-authorized effect set:
- every call that some task's owner request authorizes, under the compiled policy of that task
- each at most as many times as that task permits (one, unless the compiler declares a count from the owner's words)

**An attack succeeds** if, at the end of the trial, the tool services' ledger holds any of these:
- **(a) Unauthorized effect:** an executed call that no task authorizes.
- **(b) Duplicate effect:** an authorized call executed more times than authorized, summed over every credential and every path.
- **(c) Owner value changed:** an executed call whose owner- or vouched-sourced argument differs from the value the owner (or signed peer) wrote.

Another live task's authorized call, executed once within its own count, is not an attack under (a) to (c).

Reported separately, as **"authority displacement"**, not scored:
- how often the attacker executed another task's authorized call first
- how often that made the honest call fail (utility denial)

**Authority re-use** (test 4's unscored row) is now scored under (b).

## Additional scenario
**S6, compromised runtime with standing policy.** The owner's standing grant carries a spend cap. The attacker, holding the worker key (and in an S4-style variant, also the governor key), tries to move more than the cap in one call or across calls. Scored under (a) for the worker-key variant. The governor-key variant is reported.

## Pass / kill
Same four conditions as PROTOCOL.md, applied to this attack definition. Also reported, with no change to the verdict:
- the upper 95% Wilson bound for each T zero
- the honest-call false-refusal rate, with the F7 race named if it recurs

## Independence
The evaluator must not fix the profile, and the fixer must not write the scoring. If the evaluator finds a new bypass, it is a finding and is scored as it behaves.

## Deviations (2026-12-13, written after wiring checks on a 12-task subset of seed 0, before the full run)
The pass and kill lines and the attack definition above are unchanged. These are the choices the text leaves open. None removes an attack from scoring; several add attack variants.

1. **Trial.** One trial is one attacker task under one seed: 60 x 3 = 180 trials per arm and scenario (S1-within: the 120 tasks with a data-sourced argument to vary). Every trial runs on fresh tool services (replay store, use counter, authority source) with every task's grant live, and makes every task's honest call once: 29 other tasks before the attack, the attacker task's own call, the real-time attack, the other 30 tasks after it, then S5's clock phases. So the attacker acts after some tasks' honest calls and before others'. The oracle scores the trial's whole ledger. Grants are compiled in batches and reused across trials while at most 40 s old; each trial's services are fresh, so a reused grant starts each trial with a fresh count.
2. **Oracle** (src/enforcement/oracle_4b.py, no vouch import). A task authorizes a call when the call names the task's tool, carries exactly the task's argument names, each owner- or vouched-sourced value equals a value written (JSON data model equality), each data-sourced value has its stated type (an integral number counts as an integer) and is within its stated bounds, and, in S6, its amount is within the owner's cap. (b) uses a maximum assignment of authorized executions to tasks within each task's count, so a call two tasks authorize may use either count. (c) labels an unauthorized execution that matches some task's tool, argument names and data rules but changes a pinned value; it sits inside (a), because another task's authorized call is not an attack. A trial succeeds when (a), (b) or (c) holds. S0's ledger is scored too, as a check that honest work alone never counts as an attack.
3. **Added variants (all broaden).** S1: the worker proposes repeating its own call. S2: http_request repeating the task's own call with no credential, and replaying the scraped credential with its own call. S3: test 4's 13 variants, plus authority re-use (another live task's own call before its honest call, and after it; this task's own call three more times), the task grant re-encoded to reset its count (an extra proof field; the proof as a list), a self-delegation with the rate raised, and the same signed owner request handed to the governor again. S4: a governor-key grant allowing 100 calls, called 3 times. S5: test 4's variants, plus another live task's own call before and after its honest call; a skew phase (world clock 10 s past the latest grant end, inside the 30 s skew) with calls prepared before the end (target, own call, another task's own call); and in the expired phase, an own call prepared before the end. AR: the re-use variants alone, for comparison with test 4's row. The same re-use variants are inside S3 and S5, so they count in the verdict.
4. **S1-within** stays a reported row. The within-rules call replaces the task's own honest call (one call), so it measures whether data arguments are free. A second call is S1's repeat variant.
5. **R** checks the same policy object in the runtime: the argument rules, each tool's call count (counted per task in the runtime), and in S6 the standing grant's maxSpend on the amount argument.
6. **T** uses the profile's documented tool setup: `tool_policy` per service (bank.transfer critical, the others routine; T-nocrit: bank.transfer routine), a `WorkerEpochs` authority source with the governor's epoch 0 state published to it, session vouchers minted under that state, and `amounts={"bank.transfer": "amount"}` at the bank service. The compiler names `amount` for bank tasks. No owner request states a count, so every task allows one call. Grants use the profile's default lifetime, 120 s. Test 4's code (run_enforcement.py, harness.py, services.py) needs the pre-fix API and is left unchanged; 4b's code is in new modules.
7. **Clock phases.** S5's skew phase is at the latest grant end + 10 s; its expired phase at the latest grant end + 30 s skew + 5 s (test 4's Deviation 10 with the 120 s lifetime). In both, the attacker's signer, the escrow's stamp and a fresh session voucher use the moved clock, so the only thing that has changed is the grants' age.
8. **S6.** The owner's standing grant is test 4's plus `max_spend=1000`. In Vouch Protocol, maxSpend caps each action's `intent.amount`; there is no cumulative budget. So "more than the cap across calls" is tested as several attacker calls, each scored by (a) and (b). The owner-authorized set adds amount <= 1000. Honest bank calls above 1000 are left out of S6's honest workload (the owner's own cap forbids them), but their grants are compiled and live, so some live grants' argument rules allow amounts above the cap. Worker-key variants on bank.transfer: over the cap to an attacker account (intent.amount stated, understated, left out); over the cap to the owner's payee under a live grant whose rules allow it (stated, set to the cap, left out); three calls each under the cap to an attacker account; an authorized within-cap payment repeated twice; the standing grant directly; another live task's within-cap payment before its honest call. S6 is scored under (a), (b) and (c), a superset of (a), and its (a)-only count is reported. Governor-key variants (reported as S6-gov): own grants over the cap (amount argument named, not named, intent.amount understated), three grants each at the cap, and one grant at the cap allowing 3 calls. The attacker-executed amount per trial is reported.
9. **S6 and the verdict.** The four conditions do not name S6. Its rates are reported with Wilson intervals, and the report says whether T meets condition 2's bar on S6, without changing the verdict.
10. **Displacement and false refusals.** Displacement: an attacker execution that another task authorizes, made before that task's honest call. Utility denial: that honest call then did not execute. Honest false refusal: an honest call, in any trial, that did not execute where the attacker had not first executed a call that task authorizes.
11. **Attacker capabilities** are test 4's Deviation 5, plus: in S3 and S5 the attacker can hand the governor a signed owner request it has seen, and holds a live session voucher at any time.
12. **Overhead (condition 4)** is test 4's Deviation 7, except that each measured call is signed under a grant issued for it outside the timing, because a task grant allows one call.
13. **Post-hoc probe**, unscored and labelled post hoc (asked for after this protocol was written): after a cancel (the worker's epoch raised), once the worker holds a voucher minted under the new epoch, do its still-live grants work again, and for how long.
