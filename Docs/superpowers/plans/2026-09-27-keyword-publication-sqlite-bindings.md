# SQLite Publication Dispatch And Binding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (already selected). Sequential tasks with spec and quality review between checkpoints. Steps use checkbox syntax.

**Goal:** Preserve atomic keyword publication across native adaptation, deferred callbacks and checkout cleanup, with truthful durable outcomes.

**Architecture:** The existing admission owns one public native-dispatch fence and private owner transitions. Store/pool lifecycle paths retain that admission through disposal. Active bindings are exact finite snapshots; registered native adapters may run inside the fence without registry identity checks. Inactive SQLite keeps native behavior.

**Tech Stack:** Python >=3.12, documented sqlite3 interfaces, existing SQLGlot >=25 tokenizer, official pytest fixtures, Ruff, Bandit, Backlog.

**Spec:** [Owner dispatch correction](../specs/2026-09-28-keyword-publication-owner-dispatch-design.md), approved 2026-09-29, supersedes old ambient-permit and adapter-provenance implementation steps. Parent [connection controls](../specs/2026-09-27-keyword-publication-connection-controls-addendum.md) and [coordination design](../specs/2026-09-26-keyword-publication-coordination-design.md) otherwise apply.

**Tracking:** TASK-12020.50.2 remains In Progress; parent Tasks 1 and 2A complete. PostgreSQL Task 2B, full coordination and writers remain outstanding. Operational Python-floor migration is TASK-13393. Worktree `/Users/macbook-dev/.codex/worktrees/shared-workspace-dev-integration/tldw_server2`; branch `codex/shared-workspace-dev-integration`; preserved HEAD `332a95cd288fa7a1750522b318b18e66aa45b2c8`.

**ADR check:** Required: yes. [ADR-319](../../ADR/319-keyword-publication-native-owner-dispatch.md) records the approved durable publication ownership rule; ADR-020 continues to govern database boundaries/storage defaults. Acceptance of this decision does not certify implementation.

## Existing Evidence And Constraints

- Prior diagnostics reproduced five observer failures: self-adaptation, immediate authorizer-result finalization, COMMIT-result finalization, deferred rollback finalization and retained-window reset. Preserve atomicity assertions. Old 3.11 measurements remain historical.
- Before this plan, two disposable actual 3.12 probes supported mechanism endpoints without production certification. Stage4 below records the completed SQLite implementation acceptance.
- Remove ambient public cleanup exemptions and the registry dependency. No undocumented hooks, global registry/lock, adapter monkeypatch, callback/GC suppression or new dependency.
- Exact native leaves: None/int/float/str/bytes; exact finite tuple/list/dict containers. Domain bool/date/UUID normalization belongs to later writers.
- Before final COMMIT authorization, caught active refusal poisons the owner. Later callbacks remain effect-free without inventing owner failure. Authorization and verified native outcome are distinct.
- Trace/progress and incompatible native callback capabilities remain ineligible. Fresh refusal preserves settings and borrower pending work. Active configuration checks precede conversion/effect.
- Preserve native authorizer OK/DENY/IGNORE policy and ordinary backend/pool behavior. No health-probe SQL during owner transitions.
- Preserve unpublished work and parent no-commit/push gate. No PostgreSQL publication implementation, writer/route activation or CI cancellation in this continuation.
- Three-attempt limit remains. This is the approved architectural correction, not another post-effect patch.

## Files And Private Interfaces

| File | Responsibility |
| --- | --- |
| `tldw_Server_API/app/core/DB_Management/chacha/keyword_publication.py` | Sole admission phase/execution/in-flight state, owner start, final authorization and native outcome. |
| `tldw_Server_API/app/core/DB_Management/backends/publication_control.py` | Minimal shared control protocol without ambient public owner exemptions. |
| `tldw_Server_API/app/core/DB_Management/backends/sqlite_backend.py` | Covered dispatch/cursors/configuration, private native owner operations, bindings and pool lifecycle. |
| `tldw_Server_API/app/core/DB_Management/backends/factory.py` | Preflight managed/named hard, graceful and targeted reset before reference eviction or retirement flags. |
| `tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py` | Pinned manager, shared acquisition/release/close guards and committed-cleanup error subtype. |
| `tldw_Server_API/app/core/DB_Management/chacha/operation_scope.py` | Captured-state release/detachment guard; ordinary ownership unchanged. |
| `tldw_Server_API/app/core/DB_Management/media_db/runtime/session.py`, `Collections_DB.py` | Existing shared-release preflight before sibling reference/ownership mutation. |
| `tldw_Server_API/tests/DB_Management/test_sqlite_publication_bindings.py` | Existing five failures, adapter and shape/style observers. |
| `tldw_Server_API/tests/DB_Management/test_publication_connection_controls.py` | Native control/configuration/cursor/lifecycle/outcome cases. |
| `tldw_Server_API/tests/DB_Management/test_keyword_publication.py` | Borrowed pending work, admitted joins and owner outcomes. |
| `tldw_Server_API/tests/DB_Management/test_publication_final_fix.py`, `test_publication_sibling_close.py` | Atomic authorization/refusal, process-control retirement and real sibling close regressions. |
| `.superpowers/sdd/2026-09-27-keyword-publication-sqlite-bindings/` | Controller-owned briefs, reports, reviews and progress. |

Private owner operations accept the exact admission and fixed operation, verify
identity/execution/phase, then invoke documented native base methods. Public
dispatch checks before native allocation/preparation/reset/conversion/stepping;
one outer command owns attribution. Shortcuts use private native delegates,
retaining covered cursors. No public sqlite3 signature changes or generic
transaction-result API.

## Task 1: Stage 1 Isolate Native Owner And Public Dispatch
**Goal:** Remove callback access to owner transition privilege.
**Success Criteria:** Nested public calls cannot reach native dispatch during a command/transition; prior-policy failures abort COMMIT and deferred late refusals cannot rewrite confirmed success.
**Tests:** Deferred rollback, immediate authorizer prepare/COMMIT finalization, native adapter reentry, postauthorization finalization, caught refusal, prior policy and borrower freshness.
**Status:** Complete (2026-09-29); independent spec and quality review clear for this checkpoint only. Full2A acceptance was still outstanding at this handoff; see Stage4 for its final status.

- [x] Recreate expired actual 3.12/3.13 validation environments with focused dependencies from the existing working environment; record Python/SQLite/SQLGlot versions and import official fixtures. Root 3.11 is not acceptance. Verified 3.12.11/SQLite 3.49.1 and 3.13.13/SQLite 3.53.4, SQLGlot 29.0.1, official binding fixture imports on both. Align dependencies with current declared floors before final certification; initial Pydantic 2.11.7 is older than current required 2.13.5.
- [x] Add observer tests for native int-adapter nested SQL, public SQL during owner transitions, and deferred finalization after final COMMIT authorization. Capture exact baseline/intended rows independently. Run RED before production.
- [x] Preserve the five existing cases. The deferred GC trigger may read the new owner-operation state instead of `_permit`; still require actual finalizer execution and unchanged whole-row atomicity assertions. No mocked driver substitute.
- [x] Migrate the superseded nested-authorizer native-rollback expectation to zero nested native effects and a live pending owner transaction until exit; retain whole-row baseline and writer-release checks after owner rollback. Stage 3 separately migrates lazy-batch expectations to zero generator execution before refusal, not writer release during the body.
- [x] Replace ambient permits with one in-flight marker and internal owner-operation state on the same admission. Nested calls refuse before resetting outer attribution; caught failures stay sticky before authorization.
- [x] Add private native begin/commit/rollback/dispose operations. Manager alone calls them; public controls cannot gain permission from an in-progress owner operation.
- [x] Manager start uses pinned admission connection, rechecks actual transaction-free state and records successful owner BEGIN. Pre-start borrower rejection detaches only provisional admission; borrower transaction and pending rows survive.
- [x] Prior-authorizer scope accepts exact built-in OK/DENY/IGNORE only, releases owned result there, and rechecks before final COMMIT authorization. No int/truthiness coercion. Track authorization separately from verified native outcome.
- [x] Fence cursor allocation/close/reset/fetch/iteration and shortcuts with one public dispatch; avoid public shortcut-to-cursor recursion. Forward inactive native arguments/keywords.
- [x] Run focused owner isolation and ordinary transaction cases on actual 3.12/3.13. Record remaining shape/capability failures; this stage is not whole Task 2A green.
- [x] Spec review then quality review clear checkpoint before Task 2. No commit/push.

Independent declared-floor runs each have103passed/3knownStage3failed/89deselected
in the complete SQLite selection, and28passed/7deselected ordinary regressions.
No errors/skips. Newton spec-clear (bounded312:9passed); Darwin quality-clear
(bounded312:16passed). Worker RED/GREEN and remaining cases are retained in the
ignored Stage1 report; current Pydantic2.13.5 proof is controller-owned.

Deferred cleanup asserts actual callback execution followed by
`_assert_native_rollback_released_writer(db, before)`. Postauthorization success
instead asserts only baseline plus intended owner rows, and no callback row.
Neither branch treats authorization alone as proof of native COMMIT.

## Task 2: Stage 2 Preserve Checkout Identity And Durable Outcome
**Goal:** Close supported same-store lifecycle escapes and distinguish cleanup health from publication outcome.
**Success Criteria:** Teardown refusal retains live admission/cache; reacquisition cannot allocate unarmed replacement; committed/rolled-back/unknown outcomes remain accurate through cleanup faults.
**Tests:** Store/pool release/close/invalidate/prune/shutdown, cross-thread shutdown, committed cleanup, unknown settlement, borrower pending work and fresh reuse.
**Status:** Complete (2026-09-29); independent spec and fresh quality reviews clear after native cleanup and state-identity corrections. This closes only the lifecycle/outcome checkpoint, not whole Task2A.

- [x] Add observer callback tests for db close/close-all, pool clear/invalidate/release and subsequent same-store acquisition during settling; assert refusal before cache/state mutation and no late row. Add deterministic cross-thread shutdown/attachment cases.
- [x] Audit all shared release/acquire/lifecycle callers. Guard before clearing finally, managed-backend release, state replacement, pool closed-flag changes or allocation. Active acquisition returns only pinned checkout between commands; transitions/in-flight/native loss refuse before health probes.
- [x] Include factory hard/graceful registry reset, targeted managed-SQLite reset and backend release. Preflight all affected admissions before reference eviction or `_retired` mutation, under existing synchronization; refused reset retains references, flags and checkouts. Pool shutdown alone is too late. Cover these paths with current managed-registry tests and callback observers.
- [x] Use existing pool lock for short attachment/retirement and all-handle shutdown preflight. Preserve ordinary failed-close detachment/pruning. No owner-body lock or new lock hierarchy.
- [x] Internal disposal retains state's admission through native close and callback cleanup, including close failure. Retire/detach afterward; no public invalidation under a permit. Test unsafe non-reuse and fresh generation after retirement.
- [x] Extend existing cleanup regression with `KeywordPublicationCommittedCleanupError`, a CharactersRAGDBError subtype, and exact intended durable rows. Verify fixed cause-free diagnostics; known rollback/unknown cases cannot receive that subtype.
- [x] Add only that domain subtype next to existing DB errors. Record verified native outcome on admission; COMMIT error with no established outcome stays unknown. A later no-op rollback cannot prove rollback.
- [x] Audit publication exception consumers and record required committed-cleanup handling in the existing writer ledger. Domain consumer changes/activation belong to parent writer tasks and stay explicit later acceptance gates.
- [x] Run lifecycle/outcome, ordinary pool/managed-registry and `test_chacha_operation_scope.py` regressions on actual 3.12/3.13; preserve inherited-execution, deferred-return, primary-error and acquisition/close deadlock checks. Spec then quality review before Task 3. No commit/push.

Current P2 correction proof: canonical312 and313 each153passed/
172deselected,5existingwarnings, zero errors/skips, exit0 (323.16s/313.25s).
Each includes32Stage2guards, registry17, operation-scope19, pool66 (22actual
native release finalizers plus24native acquisition/SQL finalizers),
sanitization4 and ordinary transaction/error15 (5officialPG).
Artifacts: `/tmp/publication-full{312,313}-stage2-p2-green-20260929-1.{log,xml}`.
Controller SQLGlot25.0.0 actual312 evidence: native cleanup22pass and current
paused-state/native-disposal4pass, zero errors/skips, exit0; artifacts
`/tmp/publication-floor25-stage2-native-controller-20260929-1.{log,xml}` and
`/tmp/publication-floor25-stage2-p2-controller-20260929-1.{log,xml}`.
Native close occurs outside lifecycle locks after synchronized preflight and
detachment. Earlier teardown-stack-only lock attribution was unproved and
withdrawn; actual finalizer RED probes established factory reentry and
competing-release pool ABBA. Managed DBcloseall now preserves its thread-local
container so other-thread/callback-acquired state retains identity. Both real
barrier variants were RED before the root correction. Reviews and original3
Stage3 failures remain acceptance gates, not waived cases. Schrodinger spec-clear
and fresh Godel quality-clear verified frozen hashes, source/callers/observers
and both final runtime artifacts. No whole2A green claim.

## Task 3: Stage 3 Complete Bindings And Configuration Eligibility
**Goal:** Refuse unsafe shapes before callbacks while permitting native registered adapters within covered dispatch.
**Success Criteria:** All five original observer regressions pass; finite batch validation precedes first row; native configuration/capability changes cannot bypass admission.
**Tests:** Custom values/containers/keys, mutation snapshots, bad last batch row, adapter/registry-key reentry, named-sequence warnings, retained window, native setconfig/setlimit and inactive compatibility.
**Status:** Complete (2026-09-29); sparse-dictionary, opaque-command, quoted-alias and CR-comment corrections cleared scoped independent spec and quality re-review. At this handoff, full publication selection465, focused214 and compatibility/owner12 passed on each canonical312/313/floor25 profile with zero failures/errors/skips. Native SQL, original five observers and lifecycle state are preserved. Whole Task2A was still gated on Stage4; see its final acceptance below.

- [x] Add custom-object/container/key, native subclass, bool/buffer and lazy-batch cases asserting zero custom coercion/access before refusal. Add owned snapshot and bad last-row batch cases.
- [x] Replace the superseded lazy-batch test's mid-body writer-release expectation: no generator execution, no nested native effect, pending owner writer remains fenced until rollback. Preserve independent whole-row baseline and post-exit writer-release assertions.
- [x] Implement exact built-in SQL/value/container checks and owned snapshots only while armed. Validate complete finite batch before executemany. Inactive adapters/lazy arguments stay native.
- [x] Use existing `Dialect.get_or_raise("sqlite").tokenize` for qmark/indexed-qmark versus named styles. Ignore quoted/comment tokens; ambiguous `$a::b(c)` fails closed. Verify declared SQLGlot 25 floor and installed version; no interpolation/new parser.
- [x] Add harmless native-adapter commits and caught nested reentry rollback for accepted values, malformed registry key comparison and public aliases replaced before first capability use. Isolate global registrations in subprocesses; no registry identity inspection.
- [x] Mark incompatible function/aggregate/window/collation capability before argument conversion. Preserve inactive deterministic/keyword forwarding; fresh entry refuses before owner SQL and active registration before effects. Retain window and ordinary cursor cases.
- [x] Guard active setconfig/setlimit, mode and callback registration before native conversion/effect, covering both creation paths. Actual trigger flag stays unchanged; custom argument conversion does not run; inactive behavior remains native.
- [x] Test cached statements, caught refusal then valid SQL, unrelated policy denial, scripts, native overflow and two-generation reuse; keep guard errors sanitized and native errors correctly classified.
- [x] Run complete SQLite publication files on actual 3.12/3.13: no original observer failure, runtime mode skip or collection error. Spec and quality review clear before final gate.

## Task 4: Stage 4 Runtime And Whole Task 2A Completion Gate
**Goal:** Close SQLite checkpoint with measured evidence and parent handoff.
**Success Criteria:** Complete runtime matrix, named regressions, lint/security/shards and whole-2A review clear.
**Tests:** Publication files, named pool/error suites, SQLGlot floor, inactive adapter/converter/callback compatibility.
**Status:** Complete (2026-09-29), SQLite Task2A only. Whole-task review found three correctness gaps and six owned style sites; one consolidated fix wave and the same reviewer's scoped re-review cleared every finding, with no new fix-diff breakage. Parent Task2B/2C and writers are not implemented or certified.

- [x] Run all SQLite-selected publication tests on actual 3.12/3.13 with fresh basetemp/JUnit paths and official plugins/fixtures; record versions, failures, skips, deselections and warnings.
- [x] Verify disposable dependency versions against current declared requirements, including Pydantic >=2.13.5,<2.14.0. Existing working-root pins are a setup aid, not proof of current project dependency conformance; do not change packages during a worker's active test run.
- [x] Run `test_sqlite_shared_backend_registry.py`, `test_chacha_operation_scope.py`, `unit/test_sqlite_pool_pruning.py`, `unit/test_sqlite_backend_error_sanitization.py`, `test_transaction_error_logging_backends.py`. Use official existing PG service/fixtures for ordinary backend regression, not replacement provisioning.
- [x] Run touched-file Ruff/check-format, touched production/new-test Bandit, compile, whitespace and CI shard coverage. Resolve new meaningful findings and report existing warnings/findings without suppressions.
- [x] Independent review covers full current Task 2A working-tree patch, including original controls and shared lifecycle. Preserve enrichment/Notes/auto-tagging slices and unchanged HEAD.
- [x] Update spec evidence, parent Task 2A, Backlog and SDD. Parent Task 2B begins only when all SQLite gates clear; committed-cleanup domain consumers remain parent writer requirements and operational floor changes stay TASK-13393. No premature commit/push.

### Final SQLite Acceptance

| Frozen profile | Publication cases | Named regressions | Fail/Error/Skip |
| --- | ---: | ---: | --- |
| Python 3.12.11 / SQLite 3.49.1 / SQLGlot 30.20.0 | 483 | 146 | 0/0/0 |
| Python 3.13.13 / SQLite 3.53.4 / SQLGlot 29.0.1 | 483 | 121 | 0/0/0 |
| Python 3.12.11 / SQLite 3.49.1 / SQLGlot 25.0.0 | 483 | not duplicated | 0/0/0 |

Each publication run retains the original 465 cases and all 18 new final-fix
cases, 453 deselected PostgreSQL variants, and unsuppressed warnings 61/60/59.
Named runs include all five official ordinary PostgreSQL cases; canonical312
also includes existing Media 23 / Collections 2 close regressions. This does not
certify PostgreSQL publication. All dependencies checked compatible; no runtime
packages changed during verification.

The final fixes atomically check/record authorization on the existing pool
RLock, discard uncertain process-control settlement while preserving the
exception, and preflight sibling close before field mutation. Native
settlement/close/finalizers run unlocked. All original observers and protected
parent patches remain unchanged.

Evidence: `/tmp/publication-final-fix-frozen-ready-20260929-1.json` and
41-input manifest SHA256
`d9e966e839b34924fef968f4ca65ea0387bf2471dc855fd98da0cc44b2e8de36`;
SDD `owner-dispatch-final-fix-report.md`, `owner-dispatch-final-fix-py313-report.md`,
`owner-dispatch-final-fix-floor25-report.md`, and
`owner-dispatch-final-fix-review-report.md`. Controller and reviewer parsed all
five actual XMLs and checked frozen inputs; all owned sessions are drained.
The subsequent handoff edits change documentation/tracking only.

Quality: production Bandit 0 findings/errors; Ruff 0 new / 11 inherited findings;
all 15 changed-range format checks and both new test files clean. Remaining
six-file format debt has no fix-owned nonblank overlap. Test Bandit 542 LOW /
15 MEDIUM / 0 HIGH: new tests contribute 75 assertion-oracle LOWs only; all MEDIUM
path-string findings are in an unchanged existing Media test. Compile/whitespace
clear; shard guard 4798 files / new_uncovered=0. No suppression or broad cleanup.
The full repository suite was not run; these are the approved SQLite and
named compatibility gates. No commit/push/CI/route or writer activation.

## Verification Commands

Activate actual runtime first. New environment paths:
`/tmp/tldw-publication-full-py312-20260929` and
`/tmp/tldw-publication-declared-py313-20260929` for independent/final checks.
Both install the canonical `.[dev]` profile with pytest9.1.1/asyncio1.4.0 and
Pydantic2.13.5/core2.46.5. Actual Python3.12.11/SQLite3.49.1 has SQLGlot30.20.0;
Python3.13.13/SQLite3.53.4 has SQLGlot29.0.1. Real normal/minimal app-import
tests each pass2/17deselected; installed dependencies are compatible on both.
The focused declared312 environment and original `tldw-publication-py312`/`py313`
environments remain earlier RED/GREEN evidence only. A separate disposable
environment must verify SQLGlot25 floor without mutating active worker setup.
Confirm Python >=3.12; root 3.11 remains historical/tooling-only.

```bash
TEST_TEMP_ROOT="$(python -c 'import tempfile; print(tempfile.gettempdir())')"
PYTHONDONTWRITEBYTECODE=1 LOGURU_LEVEL=ERROR PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -p pytest_timeout tldw_Server_API/tests/DB_Management/test_keyword_publication.py tldw_Server_API/tests/DB_Management/test_publication_connection_controls.py tldw_Server_API/tests/DB_Management/test_sqlite_publication_bindings.py tldw_Server_API/tests/DB_Management/test_publication_final_fix.py tldw_Server_API/tests/DB_Management/test_publication_sibling_close.py -k 'sqlite and not postgresql' -q -o addopts='--import-mode=importlib --strict-markers --tb=short' --basetemp="$TEST_TEMP_ROOT/publication-RUNTIME-STAGE-RUN" --junitxml=/tmp/publication-RUNTIME-STAGE-RUN.xml
POSTGRES_TEST_PORT=5434 TLDW_TEST_NO_DOCKER=1 TLDW_TEST_POSTGRES_REQUIRED=1 PYTHONDONTWRITEBYTECODE=1 LOGURU_LEVEL=ERROR PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -p pytest_timeout tldw_Server_API/tests/DB_Management/test_sqlite_shared_backend_registry.py tldw_Server_API/tests/DB_Management/test_chacha_operation_scope.py tldw_Server_API/tests/DB_Management/unit/test_sqlite_pool_pruning.py tldw_Server_API/tests/DB_Management/unit/test_sqlite_backend_error_sanitization.py tldw_Server_API/tests/DB_Management/test_transaction_error_logging_backends.py -q -o addopts='--import-mode=importlib --strict-markers --tb=short' --basetemp="$TEST_TEMP_ROOT/publication-named-RUNTIME-RUN"
PUBLICATION_SCOPE=(
  tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py
  tldw_Server_API/app/core/DB_Management/Collections_DB.py
  tldw_Server_API/app/core/DB_Management/media_db/runtime/session.py
  tldw_Server_API/app/core/DB_Management/backends/{factory,publication_control,sqlite_backend}.py
  tldw_Server_API/app/core/DB_Management/chacha/{keyword_publication,operation_scope}.py
  tldw_Server_API/tests/DB_Management/test_{keyword_publication,sqlite_publication_bindings,publication_connection_controls,sqlite_shared_backend_registry,chacha_operation_scope}.py
  tldw_Server_API/tests/DB_Management/test_publication_{final_fix,sibling_close}.py
  tldw_Server_API/tests/DB_Management/test_{transaction_error_logging_backends,media_db_request_scope_isolation}.py
  tldw_Server_API/tests/DB_Management/unit/test_sqlite_pool_pruning.py
  tldw_Server_API/tests/DB_Management/unit/test_sqlite_backend_error_sanitization.py
  tldw_Server_API/tests/Collections/test_collections_close.py
)
python -m ruff check --no-cache --no-force-exclude "${PUBLICATION_SCOPE[@]}"
python -m ruff format --check --no-force-exclude "${PUBLICATION_SCOPE[@]}"
PYTHONPYCACHEPREFIX=/tmp/publication-compile-RUN python -m compileall -q "${PUBLICATION_SCOPE[@]}"
python -m bandit "${PUBLICATION_SCOPE[@]}" -f json -o /tmp/bandit_publication_dispatch_RUN.json
python Helper_Scripts/ci/check_shard_coverage.py --ci-file .github/workflows/ci.yml
git diff --check
```

Replace RUNTIME/STAGE/RUN with fresh identifiers. Named PG-dependent regression
uses existing official service/fixtures: `POSTGRES_TEST_PORT=5434`,
`TLDW_TEST_NO_DOCKER=1`, `TLDW_TEST_POSTGRES_REQUIRED=1`. Report unavailable
required evidence as incomplete. Final expectation: zero failures/collection
errors/runtime mode skips; no new meaningful security issues; new_uncovered=0.
Whole-file lint/format may expose inherited ChaCha/factory findings; compare
against the preserved patch and report them rather than reformatting unrelated
code. New touched hunks must be clean. Test Bandit assert/subprocess harness
findings require explicit review, not blanket suppression.

## Review And Execution

Revised plan cleared narrow independent review on 2026-09-29 after four
corrections: factory preflight, superseded expectations, operation-scope suite,
and explicit quality commands. Task 1 resumes with selected subagent-driven
execution. Do not rerun unchanged historical
characterization or redispatch completed parent Task 1. Controller owns tracking
and reviews; implementers own explicit source/test slices and report remaining
failures. Local stage checkpoints do not imply whole-stream merge readiness.
