# Reading digest fixture ownership — native follow-up

Association: root recorded this bounded unit under TASK-13260.278.18.83 before edits. Root owns that shared task, publication and hosted evidence; this unit creates no task ID and does not change another task record.

The consumed old-fcab Windows Python 3.13 release Collections job145413554730 reports `total == 1` receiving2 at `test_reading_digests.py:381`. Its historical cause remains unproved. Source shows a fixed cwd directory reset with ignored errors, factory-managed pools that are not retired by facade `close()`, and a scheduler singleton with a user-only facade cache that survives main reload. A competing worker is a separate unproved alternative; no worker/admission flag will change.

Scope: only the `client_with_user` fixture and necessary imports in `test_reading_digests.py`, the new pure CI control `test_reading_digest_fixture_ownership.py`, and this uniquely named plan. Every original test body, action, assertion and budget remains exact. No production, registry, worker, scheduler implementation, global-plan or task edits.

ADR check: **ADR required: no.** This applies existing fixture-owned SQLiteBackend and `from_backend` patterns from `test_reading_highlights_page.py:23–47`, without changing persistence, public APIs, production lifecycle or admission rules. Accepted ADRs remain unchanged.

## Stage 1: Prove fixture isolation and ownership

**Goal**: Run the actual unchanged fixture body through fixed inert lifecycle boundaries.
**Success Criteria**: Genuine RED exposes repeated-root reuse under a modeled ignored reset refusal and missing owned-backend lifetime. No app, SDK, HTTP, DB, filesystem qualification, process, thread, loop or native execution is used.
**Tests**: Pure named-source CI control; only the literal app-main import is removed and app reload, client, backend constructor and path boundaries are explicit inert protocol endpoints. No installed modules or database success behavior are fabricated.
**Status**: Complete

## Stage 2: Own the fixture resources

**Goal**: Use official `tmp_path`, one real fixture-owned SQLiteBackend for hosted execution, lexical user222 facade binding and isolated scheduler singleton lifetime.
**Success Criteria**: Delegate other users unchanged; close only this backend after TestClient shutdown; exact lexical settings/env/factory/scheduler restoration, including startup/body/cleanup failure. Preserve all original tests and admission.
**Tests**: Identical RED controls become GREEN; explicit retained-state, missing-close and foreign-close negatives remain detected.
**Status**: Complete

## Stage 3: Verify and freeze

**Goal**: Freeze the smallest reviewable candidate and its evidence.
**Success Criteria**: Original test byte/AST inverses, scoped baseline/current syntax/Ruff/Black/raw Bandit/quality, meaningful negative controls and source/plan hashes recorded. Intrinsic trusted-AST execution findings remain unsuppressed for independent security review.
**Tests**: Pure controls only, no global conftests or application imports. Real filesystem/DB/API and native Windows owner qualification remain hosted-only and OPEN; no exact historical-cause claim.
**Status**: Complete

## Stage 4: Independent review and hosted qualification

**Goal**: Root independently reviews actual/index scope before normal publication.
**Success Criteria**: Review findings resolved; source freeze preserved until root release. The original `total == 1` and complete hosted owner still decide runtime acceptance.
**Tests**: No local substitute for the original DB/API cases; no retry, skip, widened assertion, global pool drain or foreign close.
**Status**: In Progress

## Frozen candidate evidence

The original fixture source is `178cca97f9febaa7349a11e3e8f32beba7b3f25250c6c3c8faf2c800d9b33bce`. Before its change, two actual-body ownership controls produced **2 FAIL / 0.008s / natural exit1**: the old fixed cwd root was reused after an explicitly modeled ignored reset refusal, and the fixture did not supply its owned backend. This is deterministic fixture-boundary RED, not a reproduction of the historical Windows filesystem or database cause.

The exit-bound final receipt is **9 PASS / 0.047s / natural exit0**, `runtimeGuardAttempts=0`, and `importHookRestored=true` (the preceding same-source run was9PASS/0.040s). They execute only the actual named fixture and real scheduler singleton getter bodies with explicit inert import/reload, TestClient, path, constructor and lifecycle endpoints. They do not fabricate installed modules, database rows/queries, API success or filesystem success. Missing, None and existing settings restore before outer finalizers; environment, factory descriptor and prior scheduler identity also restore. Startup/body/constructor/owned-close errors retain their identity and lifecycle verdicts. Closed inverses independently detect reused roots, retained scheduler state, omitted owned close and foreign close; setup errors cannot satisfy those negative oracles.

Hosted fixture behavior now uses `tmp_path`, the existing real SQLiteBackend/`CollectionsDatabase.from_backend` pattern, a lexical factory binding for user222 that delegates other users, and a lexical scheduler singleton replacement. Only this backend pool closes, after TestClient shutdown. The factory-managed registry and foreign scheduler/backend are not reset or closed. No worker/admission setting changes. Facade `close()` is not claimed to retire factory-managed pools: current `release_managed_backend` does not do so.

Preservation checks: all **12** other original top-level functions, including **10** original tests, are byte- and AST-exact; the nested authentication override is AST-exact; all **52** original assertion ASTs are exact. Restoring only the import block and fixture span recovers the complete baseline bytes. Original actions, `total == 1`, decorators, data and budgets remain intact. No production source is edited.

APPENV Python3.12 syntax compilation passed for baseline and both candidate Python files without importing them. Static-environment Ruff on the baseline under its correct repository filename reports inherited I001 only (exit1); current two-file scope passes (exit0). An initial off-tree probe also applied a path-dependent BLE001 check and is not used as the canonical baseline comparison. Black120 checks pass on baseline and both candidate files. The unchanged quality analyzer (`764756552836ea755f3ba9a2ae399a5cd831a173713b81b1ce3588b35b147781`) reports no flags for baseline or either candidate file; its detector and baseline are unchanged.

Raw Bandit is **52 LOW B101 / 0 errors / 0 skips** on the baseline and the same original52LOW plus **1 unsuppressed MEDIUM B102** on the new control at its fixed-source execution boundary. There is no new HIGH finding or suppression. This MEDIUM remains explicitly submitted for independent security disposition: inputs are two literal checked-in source paths and named functions with a finite inverse enum, not user/env code; the projection uses ordinary Python builtins and is not an untrusted-code sandbox. Actual app imports are removed only at the exact asserted source boundary, with unexpected imports/runtime dispatch refused by the standalone profile. This is not a claim of a security-clean raw scan.

Evidence and source diff live in the private review directory `/private/tmp/reading-digest-fixture.xLmKrB`; no Actions log/artifact is exported there. The final three-file manifest records source/control/plan hashes, evidence hashes, exact static results and open gates. Root owns the associated parent83 record and will append the reviewed receipt there.

Independent actual/index review and the original full hosted DB/API/Windows owner remain **OPEN**. No local SQLite/database, app, SDK, HTTP, browser, native, process-child, thread or loop execution occurred. The historical observed2-versus1 cause and any competing-worker contribution remain unproved. No native pass, product repair, or hosted acceptance is promoted by these pure controls.
