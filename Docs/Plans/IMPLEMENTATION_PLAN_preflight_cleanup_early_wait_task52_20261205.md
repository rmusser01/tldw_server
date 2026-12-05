# Preflight cleanup early-wait follow-up — Task52

Task: TASK-13260.278.18.83.52. This extends the existing cleanup investigation without changing its earlier elapsed-oracle history or accepting its open hosted gate.

The consumed fcab Windows integrations evidence reports `force_close_calls == [1, 1]` at the original analyzer cleanup test, after its graceful-close count, cancellation and completion assertions passed. The exact historical timer cause remains unknown. The same-head Ubuntu owner has only two separate document-generation failures. No consumed Actions evidence will be fetched again.

Scope: `preflight/context.py`, additive controls in `test_phase3_preflight_browser.py`, this plan and the official Task52 record. Preserve all existing assertions and definitions, including the 40 force-close outcome cases and task-entry deadline control. No adapter/browser-lease, checkpoint, CI, dependency or admission changes.

ADR check: **ADR required: no.** [ADR-105](../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md) ownership and [ADR-042](../ADR/042-browser-transport-admission-and-attestation.md) admission remain unchanged. This corrects an existing absolute-deadline wait boundary without introducing a public API, storage boundary or new lifecycle rule.

## Stage 1: Prove the early-wait boundary

**Goal**: Exercise the actual cleanup bodies with a finite first wait that returns empty while the existing absolute deadline still has time.
**Success Criteria**: Genuine RED exposes premature graceful force and final cleanup cancellation. The operation is a real owned asyncio task, and every child is reaped in success and failure paths.
**Tests**: Isolated fixed-source projections with strict application/SDK import refusal; literal clock/timeout expectations and real asyncio task/event completion.
**Status**: Complete

## Stage 2: Preserve the absolute deadline

**Goal**: Only after RED, rewait the same pending task set with the shrinking remainder of the original phase deadline.
**Success Criteria**: No operation retry, replacement cleanup task, budget restart, cap increase or premature release. Preserve the 30 ms shared cleanup budget and its force reserve.
**Tests**: Identical RED controls become GREEN; actual expiry still forces/cancels. Original error and caller cancellation identities survive cleanup.
**Status**: Complete

## Stage 3: Verify connected ownership and scope

**Goal**: Verify physical task retirement, shared budget accounting and untouched original behavior.
**Success Criteria**: Relevant isolated unit controls pass naturally, all owned tasks retire, original definitions/assertion ASTs remain exact, scoped syntax/Ruff/Black/raw Bandit deltas are recorded with private projection findings disclosed.
**Tests**: Additive controls plus the existing force-close and task-entry regressions through the same fixed-source profile. No application/SDK/provider/browser/server/native/runtime startup or installed-module fabrication.
**Status**: Complete

## Stage 4: Freeze for independent review

**Goal**: Freeze source, tests, task, plan and evidence hashes for root review.
**Success Criteria**: Independent actual/index review precedes publication. New-head hosted qualification and the two unresolved enhanced-browser retirement cases remain open.
**Tests**: Hash/byte/AST inverse review; no hosted or historical cause claim from local seams.
**Status**: In Progress

## Evidence and limits

The unchanged production baseline is `context.py` SHA256 `a50bcd96980a5453a23f452a6175bf5db0858d5fcf3d5d12aa0d08028ffa9e29`. The preserved browser-test baseline is `ec2872c366ba0954db1c48c35a5e60d7d094a4d15869111ec1a4a47a1f6f2b15`. The original fixture, 40 force-close cases, two task-entry cases, all 78 original top-level definitions and all 213 original assertions are exact. Whole-byte inverse checks restore both baseline files.

Before production edits, the actual-body controls produced **2 failed, 2 passed in 0.06 s**, natural exit 1: the graceful boundary forced before its 15 ms phase deadline, and the final boundary cancelled the same owned operation before its 30 ms deadline. The two passes were the import guard and a narrow actual-stdlib characterization. The latter uses one owned loop with a controlled 16 ms resolution and fixed clock for one bounded `asyncio.wait`; it establishes that an empty return can precede the monotonic deadline. It does not measure the hosted Windows resolution or identify its historical cause. The cleanup controls use finite advancing clock points at 4 ms and 5 ms; they do not make a frozen-clock rewait terminate by inventing retries or sleeps.

The implementation adds only same-task rewaits at the existing graceful and final boundaries. Both retain their original absolute deadlines, force reserve, cancellation, exception consumption and physical-task observation. No cleanup operation is retried or replaced. The original aggregate 30 ms budget is debited only by actual cleanup episodes; the external analyzer interval is not charged.

Final scoped execution: **52 passed in 0.13 s**, natural exit 0 (0.242 s child wall time). This consists of 8 additive regression cases, the 40 unchanged force-close cases, the 2 unchanged task-entry cases, and 2 private profile/stdlib checks. It is a locally isolated actual-source projection, not a full browser module or native-hosted result. The first broader run had 1 failed/51 passed because a new expiry control inspected a queued force coroutine before its real wait ran; that control was corrected without changing production code. Five separate inverses each produce exactly 1 failed/51 deselected: remove either rewait, remove either absolute-deadline check, or remove real physical-work observation.

The private profile activates the existing APPENV, disables plugin autoload and global conftests, explicitly loads pytest-asyncio/pytest-timeout with the original 300 s/thread cap, and blocks application/SDK imports with a `BaseException` refusal before source execution. It compiles only named nodes from hash-bound sources into private `task52_owned_*` namespaces; these are not installed application/SDK modules. Actual asyncio tasks/events, the real `PhysicalWork` implementation, existing cleanup-handle code and the actual committed test bodies execute. All owned tasks are reaped. No application, provider, model, browser, server, native, database or network runtime starts.

APPENV Python 3.12 syntax compilation and static Python 3.11 Ruff/Black checks pass on both touched Python files; baseline Ruff/Black also pass. Raw Bandit retains every original fingerprint: **214 LOW -> 252 LOW**, with exactly 38 additive test-assertion B101 findings, zero new committed MEDIUM/HIGH, zero errors and no suppressions. The private projection has 6 LOW assertions and one unsuppressed MEDIUM B102 at `projection.py:128`. That intentional `exec` compiles only the fixed hash-bound AST selections and closed inverse variants; no user source/path/code is accepted. Its trust boundary is explicitly submitted for independent review.

The private manifest is `/private/tmp/task52-early-wait.V5hfuJ/frozen-candidate-manifest.json`; it binds source, plan, official task, raw local proof/static reports, exact selectors, source inverses and private projection code. Independent source/security and final-index reviews remain pending. Original Task52 hosted AC3, exact historical Windows cause, full browser-module qualification, the separate enhanced-browser lease cases and the Task15472 Windows checkpoint capability gap remain **OPEN**.
