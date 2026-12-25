---
id: TASK-15722
title: Make SQLite resource head release atomic with job completion
status: In Progress
labels:
- jobs
- data-integrity
- regression
references:
- TASK-15696
- Docs/ADR/058-jobs-completion-row-identity.md
- Docs/ADR/094-jobs-resource-admission-and-domain-publication.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix the inherited SQLite single-job resource completion split commit independently of strict backend routing. If resource head release fails after the existing explicit commit, the persisted job is completed but the active slot still points to it and rejects successor admission. Preserve the public completion, lock/identity, bookkeeping, and observer contracts. Do not perform historical repair, alter bulk/cancel/fail paths, or route completion in this PR.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Write a real SQLite fixture regression that fails on the existing resource-head release fault: the error propagates but must leave job, slot, counters, outbox, and receipts unchanged, with no completion observers dispatched.
- [x] #2 Successful SQLite resource completion releases only the matching slot in the same transaction; retry after an injected failure succeeds once and successor admission increments generation without changing receipts.
- [x] #3 Preserve existing replay, expected UUID, lease, and post-commit observer semantics; PostgreSQL behavior and unrelated lifecycle paths remain unchanged.
- [x] #4 Qualify affected Jobs tests on SQLite and required real PostgreSQL without substantive skips and link the separate repair PR before routing execution.
- [x] #5 A completion observer reading independently sees the completed job and cleared head together; an unsuppressed observer error propagates but leaves successor admission available.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Read-only diagnosis on live dev 6ced097df2ae5a43fa367904019e4c8eb1d65869: manager.py:8624 explicitly commits before observer dispatch, then the existing SQLite resource context exits and ResourceMutation.__exit__ calls finish() (operations/resource.py:503,509). PostgreSQL already calls mutation.finish() before its explicit commit (manager.py:8337). Using ResourceScenario on a disposable real SQLite DB with counters/outbox enabled, admitted/acquired one Claims cluster rebuild, supplied acquired UUID/worker/lease/token, and injected sqlite3.OperationalError only at ResourceAdmissionStore.execute for the existing active_job_uuid=NULL head update. Completion raised; fresh reads showed job completed, processing counter zero, one job.completed event, unchanged request receipts, and active head still pointing at the terminal job. A new request then failed with resource active authority is invalid and a fresh snapshot showed no further changes. Log: /tmp/jobs-completion-routing-sqlite-head-probe-20261128.log. This blocks routing execution, not plan review. Suggested minimal repair for separate review: finish the applied SQLite resource transition on the existing writer transaction before explicit commit and dispatch; retain existing no-transition/context-exit paths. No implementation authorized or performed. ADR required: no new ADR; ADR-058 and ADR-094 govern unchanged.
Previously local TASK-15695; dev assigned that number to Watchlists before publication. Only this Jobs record is renumbered.
Standalone fix on dev 0cb8fe10f7. Test-first: exercise release failure/rollback/retry and independent observer visibility before the minimal applied-path SQLite change. No changes to PostgreSQL, routing or historical records.
The SQLite applied path now calls the existing idempotent mutation.finish() immediately before its explicit commit, just as the PostgreSQL path already does; observer dispatch stays after commit. No changes to PostgreSQL, replay/rejection branches, routing, schema or historical rows. No new ADR: ADR-058 and ADR-094 govern.
Both new SQLite cases failed before the fix (the injected real head UPDATE fault left committed state, and an independent observer still saw the old head), then passed. Retry, token replay, successor generation and non-dispatch are covered. Independent review found the SQLite fixture could silently select PostgreSQL from JOBS_DB_URL; verified both cases failed in fixture setup with a non-routable PG URL, explicitly selected backend="sqlite", reran both successfully with that same environment and reran the SQLite resource lifecycle file (52 passed). Ruff, changed-line Black, compileall, whitespace and Bandit pass; production and test Bandit findings match the same paths on dev, with zero scan errors (test B101 excluded on both sides).
Draft fix-only PR: https://github.com/rmusser01/tldw_server/pull/3733 (base dev). Qualification on the one-line runtime fix: 585/585 affected Jobs and Claims cases passed, zero skipped/errors/failures, including 259 pg_jobs-marked cases on required native PostgreSQL 18 and the Claims end-to-end and RLS cases. JUnit: /tmp/jobs-15722-matrix.xml. After the reviewed test-fixture pin, all 52 non-PG resource lifecycle cases passed again, including the two new cases under an ambient non-routable PostgreSQL URL in a separate run. The 38 function-size/test-mode/import/backlog checks plus 7 DB-management import checks passed. The 15 backlog checks passed again on the committed task diff. The disposable PostgreSQL test service was removed. No changes to routing, PostgreSQL runtime, or historical state; TASK-15696 remains planning-only pending merge. Status intentionally remains In Progress for review, hosted checks and the human-written Change summary.
PR #3733 is ready for review, not armed for merge. Local Superpowers source review of 0cb8fe10f7..8c3a3b0128 found no production issue. Validated inline thread 4733022085 independently: with an ambient PostgreSQL URL targeting a missing local socket, all four SQLite admission/lifecycle barrier cases failed at the contender constructor before exercising contention. Pinned only the SQLite contender to the fixture file and backend; the PostgreSQL branch and all runtime code are unchanged. With that same environment all 52 non-PG lifecycle cases passed, including the four contention variants (63 deselected). Scoped Ruff, changed-line Black, compileall, whitespace, and Bandit relative to the previously reviewed test file passed without new findings or scan errors. TASK-15696 stays planning-only until the fix merges.
Pre-merge local Superpowers review found two test gaps, no production defect. Isolated the SQLite fixture outbox by clearing JOBS_DB_URL only on the SQLite branch; the event writer reads this independently of the manager. With an unreachable ambient PostgreSQL URL, the prune test passed before the fix but the designated observer database contained zero jobs.pruned rows; the same independent read after the fix found exactly one. Added an explicit receipt comparison across keyless successor admission before token replay. All 52 non-PG lifecycle cases passed with that ambient URL; 63 were deselected. Scoped Ruff, changed-line Black, compileall, git diff --check and same-file Bandit delta passed (no new findings or scan errors). The requester explicitly waived the human Change summary for #3733 only; the PR body records the waiver. Merge through the repository queue after local sign-off. TASK-15696 remains planning-only.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
