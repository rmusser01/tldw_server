# Workflow retry terminal observation — Task175

Associated task: TASK-13260.278.18.83.175, created by root before edits.
ADR assessment: no new architecture decision. The asynchronous retry contract,
production engine, canonical tracking under ADR-059/084 and original acceptance
requirements remain unchanged.

## Stage 1: Bind source and observation controls

**Goal:** Reproduce a valid stale HTTP observation followed by newer failed-step history through the actual consumer test body.
**Success Criteria:** Private AST harness imports only stdlib/pytest and selects the actual retry test plus new committed observation controls. The old completion predicate fails on running HTTP plus two failed s1 rows before a fresh failed HTTP snapshot.
**Tests:** Closed finite HTTP/history snapshots, actual stdlib `time.sleep(0.02)` and actual pytest. No production module, route, worker, app, SDK, database/client/server/lifespan or network imports/starts.
**Status:** Complete

Original5ed jobs144556003736/144556004271/144555988855 report running versus failed
at the final retry assertion. Their consumed logs are not fetched. The engine
writes failed step state before a separate terminal run transition, while the
consumer reads HTTP first and step history second. Historical early break versus
poll-budget exhaustion remains unknown; this is a source-backed observation
defect, not proof of the historical schedule or a production fix.

New controls use only closed response/status/history objects. A scoped
`monkeypatch.context()` overrides the original dependency lookup for the duration
of the actual consumer test call and restores it on success/failure. No real
route body is changed. The private harness binds inert namespace/key objects
for those dependency names, executes no application imports and does not collect
the original integration fixture as a local runtime test.

## Stage 2: Require both completion observations

**Goal:** Require the complete retry predicate within the original budget, with terminal failed HTTP status read after observing two failed s1 attempts.
**Success Criteria:** Retain the failed-status/count/all-failed completion conjunction and read retry history before HTTP status in each iteration. Add an explicit for/else AssertionError if that full predicate was never observed. Keep one history read and one GET per iteration. Both `range(200)` loops, all `time.sleep(0.02)` calls and every original final assertion stay exact.
**Tests:** Genuine original-body RED, freshness RED and complete-predicate exhaustion RED before their respective fixes; stale initial failure, unexpected success, missing/extra history, nonfailed attempts, dependent execution and permanent nonterminal controls using the original bounds/sleeps.
**Status:** Complete

Only `tldw_Server_API/tests/Workflows/test_versions_idempotency.py`, this own plan
and the official Task175 record change. No production, route, policy, fixture
admission, timeout, skip/xfail or budget changes. No other frozen work is touched.

## Stage 3: Verify and freeze bounded evidence

**Goal:** Deliver a minimal candidate for independent root review.
**Success Criteria:** New controls pass through the actual test body; negatives fail at the preserved verdicts within the original loops. Syntax/new-block style/Ruff and raw baseline/current Bandit are recorded. Exact inverse restores baseline and all original assertion/other-function ASTs remain unchanged.
**Tests:** Entire private observation-control module, baseline/current static checks, canonical task normalization and whitespace/hash checks. The private AST execution's MEDIUM B102 finding is disclosed and not committed.
**Status:** In Progress

These are pure consumer-order controls, never a production/native pass. Root
owns independent actual/index review, normal publication and complete new-head
hosted Workflows runtime qualification. No local services, listeners, browsers,
models, SDKs, databases, clients, app lifespans, installs, signals, network or Git
mutation is authorized. Read-only immutable5ed object comparison is allowed.

### Original ec4 candidate evidence (superseded by review below)

- The regression control with the original predicate failed at the unchanged
  final `data2["status"] == "failed"` assertion: 1 failed in 0.05s, natural exit 1.
  Its first retry observation was running HTTP plus two failed s1 rows; the
  next closed observation would have been failed HTTP plus those same rows.
- With only the added terminal-status condition in the original consumer,
  the entire private selection passed: 9 passed in 27.01s, natural exit 0,
  no skips or deselections. The five budget-exhaustion controls each made
  200 real polling reads/sleeps (observed case durations 5.250–5.463s).
  No time, clock, sleep, loop bound or timeout was patched.
- The local selection contains these exact nine cases:
  `waits_for_the_terminal_run_snapshot`, `waits_past_stale_initial_failure`,
  `rejects_an_unexpected_run_status[running]`,
  `rejects_an_unexpected_run_status[succeeded]`,
  `rejects_missing_or_extra_attempts[1]`,
  `rejects_missing_or_extra_attempts[3]`,
  `rejects_dependent_execution[failed]`,
  `rejects_dependent_execution[succeeded]` and
  `preserves_the_initial_poll_limit`; all have the
  `test_retry_observation_` prefix. They call the actual retry consumer test.
  The three original integration tests and original fixture were not locally
  imported or collected; none is skipped, deselected or changed in source.
- The private harness selects only the actual retry test and the nine new
  top-level helper/control definitions by a fixed AST name set. Only stdlib
  and actual pytest are imported. `app`/`wf_mod` dependency names are inert
  namespace/key objects, and the scoped dictionary override is restored on
  both success and assertion failure. There is no copied route/worker body.
- Python 3.12.13 syntax compilation passed without importing the module.
  Whole-file Black120 baseline/current passed. Raw Ruff baseline/current both
  exit 1 with the identical inherited I001 import-order finding; new findings
  zero. The original imports remain byte exact.
- Raw Bandit baseline/current both exit 1: 8 → 24 LOW B101 findings, with all
  eight original fingerprints exact, errors zero, new MEDIUM/HIGH zero.
  The 16 new LOW findings are test assertions. Existing comments/suppressions
  remain exact; none is added. The private, uncommitted AST harness separately
  has one MEDIUM B102 (`exec`) and zero errors. This trusted finite harness is
  the explicitly approved local control, not committed runtime code.
- Reversing only the added status conjunct and removing the appended controls
  restores all original bytes and immutable5ed SHA256
  `1cd7ad76febf88081e9434574221f770d8698873566c9a8dc942978415ea0eed`.
  All 11 original assertion ASTs, the three other original function ASTs,
  both `range(200)` and both `time.sleep(0.02)` calls are exact.
- Local evidence is retained under
  `/private/tmp/task175-retry-observation.1dhzJD/` (RED/GREEN output and JUnit,
  raw static results, exact source invariants and freeze manifest). No remote
  logs/artifacts were read and no application/service/native runtime started.
  An initial inverse-check script added an extra newline to its reconstructed
  comparison; correcting that private check yielded the exact byte inverse
  above without any source change.

The local command uses the approved APPENV Python 3.12.13 and existing dependency
overlay, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `PYTHONDONTWRITEBYTECODE=1`,
`TEST_MODE=true`, `DISABLE_HEAVY_STARTUP=1`, `TLDW_TEST_NO_DOCKER=1` and
`OTEL_SDK_DISABLED=true`. Actual pytest runs the private harness with
`--noconftest --confcutdir=<private directory> -p pytest_timeout
-p no:cacheprovider`; its private ini retains the original 300-second/thread
case cap. The real stdlib 20ms sleep remains bound in the selected consumer.

The original candidate evidence above belongs to source SHA256
`ec4c465689f2e661dc87a197d9cefc46d742f804149c2163bdfc6e3484ffcd68`.
Root reopened its review for the additional freshness race below; the earlier
root CLEAR and that candidate qualification are superseded. Its original 9-pass
result, source and freeze manifest remain historical evidence only.

### First reopened review: history precedes status (851 candidate, superseded below)

Source review confirms that the counterexample is permitted:

- `WorkflowEngine.retry()` schedules `resume_failure()` and returns before its
  asynchronous `claim_failed_run_retry()` changes failed to queued
  (`engine.py:1672–1692`). The retry endpoint returns that result without adding
  a synchronous claim (`workflows.py:4200–4217`).
- GET uses `_wait_for_run_visibility()`, which immediately returns an existing
  materialized run snapshot, and builds its response from that snapshot
  (`workflows.py:1186–1200`, `2301–2363`). It does not wait for retry admission.
- The retry continuation marks running before executing the step
  (`engine.py:1375–1382`), commits the failed attempt (`1529`), then separately
  marks the run failed (`1537–1549`). DB `get_run()` and `list_step_runs()` are
  separate reads; no transaction makes HTTP and the later direct history read
  an atomic observation.

Thus old failed HTTP can be followed by two failed attempts while the actual
current retry is still running. The original stale-initial control used only
one old attempt and did not exercise this schedule. This establishes a permitted
source contract, not the historical hosted interleaving.

A small dedicated `_HistoryAdvancesRetry` subclass exposes old failed status
before history is read. Its first history read reveals two failed attempts and
advances the observable current run to running. The first subsequent HTTP read
is running; a later one is failed, or running forever for the negative variant.
The control calls the actual consumer body and inspects its closed state without
extra HTTP requests, clocks, background work or application imports.

Against the exact unchanged ec4 target-function AST, both new controls genuinely
failed: **2 failed in 0.04s, natural exit 1**. One caught false acceptance while
the current run remained running; the other reported `DID NOT RAISE` when the
terminal run never arrived. The RED full source was
`26bb5c2610782f084ffac814690f5bfcba55bd97016ed0dce98fb79ce6a1874f`;
the only additions at that point were the dedicated class and its two controls.

The corrected consumer reads step history before HTTP status and retains the
failed-status/two-failed-attempts conjunction. `_RetryObservations` now exposes
its first closed history snapshot before the first retry GET, allowing the
existing finite controls to exercise that read order. Only that helper's initial
row availability and explanatory docstrings change; all six prior control
function ASTs, representing the original nine cases, remain exact.

Final fresh verification binds source SHA256
`8514de97ff0af19fef46b94cc02e1a78a77be18dd2b80d9bc121c8b99bd8347f`:

- **11 passed in 30.44s, natural exit 0**, no skips/deselections. The selection
  is the original nine identities above plus
  `test_retry_observation_reads_run_status_after_retry_history` and
  `test_retry_observation_rejects_stale_failure_when_terminal_never_arrives`.
  Both new controls call the actual consumer test body.
- The freshness positive observes exactly `running`, then `failed`, after
  history and makes two retry GETs. The new never-terminal negative reaches
  exactly 200 history reads and GETs, observes only running status and fails
  the unchanged final status assertion. All six budget-exhaustion cases retain
  actual stdlib sleeps and 200 reads (final durations 4.957–5.216s).
- An earlier corrected-order run passed 11 cases in 29.97s before a new
  assertion was formatted. That whitespace-only change preserved the whole
  module AST; the complete 30.44s run above was then repeated against the final
  formatted source. It is the final local evidence, not the earlier run.
- APPENV Python 3.12 syntax and whole-file Black120 pass. Raw Ruff still has
  exactly the inherited I001 fingerprint, baseline/current exit 1, new zero.
  Raw Bandit is 8 → 32 LOW B101 findings, all original fingerprints exact,
  errors zero, new MEDIUM/HIGH zero. All 24 additions are test assertions;
  the three existing nosec comments remain exact and none is added. The private
  uncommitted fixed-selection harness still separately has one MEDIUM B102
  (`exec`) and zero errors, as explicitly approved and disclosed.
- The revised byte inverse removes appended controls, reverses the status
  conjunct, and restores the two-read order/comment. It recovers the exact
  immutable5ed bytes and SHA256 `1cd7ad76febf88081e9434574221f770d8698873566c9a8dc942978415ea0eed`.
  All 11 original assertion ASTs, all three other original function ASTs,
  the complete first polling-loop AST, both 200 bounds and both 20ms sleeps
  remain exact. The second loop has exactly one history read and one GET.

Reopened-review source copies, RED/GREEN/JUnit, raw static results, invariants
and the revised freeze manifest are retained under
`/private/tmp/task175-retry-observation.1dhzJD/review1/`. The approved private
profile and original 300/thread cap above are unchanged. There was no production,
app/worker/SDK/database/client/server/lifespan/native start, new remote evidence
read, network access or Git mutation.

The 851 candidate and its 11-case result above were then reopened for the
complete-predicate exhaustion hole below. Any earlier CLEAR is superseded.
Their source/result/inverse proof remain historical rather than final evidence.

### Second reopened review: exhaustion must reject every incomplete predicate

Root's independent review identified an inherited acceptance hole in the changed
consumer. Failed HTTP plus exactly two s1 rows with statuses failed/running (or
failed/succeeded) never satisfies the existing all-failed break condition. After
200 polls, however, the original final assertions check HTTP failed, count two
and no s2 row, allowing a false pass without the all-failed requirement.

The full conjunction was reassessed rather than changing one partial condition:
HTTP must be failed, there must be exactly two s1 attempts, and both must be
failed. Completion must be observed through the history-before-HTTP ordering
within the existing loop. A `for/else` now raises `AssertionError` when no
iteration met that complete predicate. Its break condition, both 200 bounds,
both actual 20ms sleeps and every original final assertion remain exact.

The new actual-body negative is parameterized as
`test_retry_observation_rejects_a_nonfailed_retry_attempt[running]` and
`test_retry_observation_rejects_a_nonfailed_retry_attempt[succeeded]`.
It uses failed HTTP and two s1 rows throughout the original polling budget.
Against the exact unchanged 851 target-function AST, both controls genuinely
failed with `DID NOT RAISE`: **2 failed in 10.10s, natural exit 1**. The RED
full source was `8e6ec468525c4fad1beb89c32222a354830693ce282daf661eb642d1ac9f114f`.
That is finite evidence of false acceptance, not a historical hosted schedule.

Final verification binds source SHA256
`50f33801e134d09f85e8d58fc2ff7d3a570165fad3ef998ec3bc707b02ba521f`:

- **13 passed in 36.67s, natural exit 0**, no skips/deselections. This is the
  previous eleven exact identities plus the two nonfailed-attempt parameters
  above. All prior helper/class/control ASTs remain exact; the only consumer
  change since 851 is the explicit exhausted-loop assertion failure.
- The complete-predicate controls cover successful conjunction, wrong run
  status, missing/extra attempt count and a nonfailed attempt while the other
  conjuncts are true. Existing stale-observation/freshness, initial poll-limit
  and dependent-execution controls remain. All eight exhausted-loop negatives
  make exactly 200 actual polling reads and sleeps; the retry negatives now
  fail at the explicit complete-predicate guard. Original dependent-execution
  verdicts remain at the preserved final assertion.
- Exact byte inverses recover both the preceding 851 candidate and immutable5ed
  (`1cd7ad76febf88081e9434574221f770d8698873566c9a8dc942978415ea0eed`).
  All 11 original assertion ASTs, the three other original function ASTs,
  the full first-loop AST, both ranges/sleeps and the complete break-predicate
  AST are exact. Each retry iteration still has one history read then one GET.
- APPENV Python 3.12 syntax and whole-file Black120 pass. Ruff retains only
  the identical inherited I001, baseline/current exit 1, new zero. Raw Bandit
  baseline/current is 8 → 35 LOW B101, all eight original fingerprints exact,
  errors zero, new MEDIUM/HIGH zero. Only three test assertions were added
  since 851; 27 overall. The same three original nosec comments remain exact;
  none is added. Private uncommitted AST execution still has the separately
  disclosed one MEDIUM B102/error zero under the explicit local authorization.

Second-review source copies, RED/GREEN/JUnit, static results, byte/AST invariants
and freeze manifest are retained under
`/private/tmp/task175-retry-observation.1dhzJD/review2/`. The private profile and
original 300/thread cap remain unchanged. No application/native runtime,
app/worker/SDK/database/client/server import/start, remote log/artifact reread,
network access, other frozen-file edit or Git mutation occurred.

This revised candidate awaits independent actual/final-index review and normal
root publication. Complete new-head hosted Workflows owner qualification remains
required; production scheduling, Windows GREEN and the historical early-break
versus budget-exhaustion cause remain unproven. Earlier 9- and 11-case passes
are retained only at their respective superseded source hashes.

## Stage 4: Hosted owner qualification (root-owned)

**Goal:** Qualify the complete repaired-head Workflows runtime owners.
**Success Criteria:** Original complete owner scopes pass without altered assertions, production behavior or admission; actual hosted evidence is retained.
**Tests:** Complete original required/admitted hosted Workflows runtime jobs, including the original affected platforms.
**Status:** Not Started

Task remains In Progress until root review/publication and honest hosted results.
