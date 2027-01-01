---
id: TASK-18748
title: Integrate reviewed Watchlists Smart Folders against current dev
status: Done
labels:
- watchlists
- smart-folders
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prepare the requested Smart Folders pull request on the current dev branch. Preserve its Watchlists and Jobs changes, resolve findings from independent reviews, and validate the integrated feature with synthetic fixtures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Carry forward only Smart Folders and preserve current dev behavior and unrelated work.
- [x] #2 Address high-impact delivery, consent, reading and selection findings with regression coverage.
- [x] #3 Record validation, blockers, rollout guidance and PR details.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reviewed the previously isolated implementation through a8023d3b03. The remote base was substantially newer. Original local Backlog IDs conflict with live tasks. This canonical integration record supersedes local tracking in the PR. Plan in Docs/superpowers/plans/2026-12-30-watchlists-smart-folders.md. ADR required: yes. Durable article identities, owner-scoped read decisions and consent are shared across services.
Renumbered to avoid an open PR. ADR required: yes. Docs/ADR/376-watchlists-smart-folders.md covers publication, shared read state and consent.
Three independent reviews covered read and review semantics, durable delivery, and semantic matching. Integrated on dev df5d26dd54. Added regression tests for replay beyond the confirmation deadline, review-only edits, numeric identity reuse, upgrade membership, delayed WebSub and provider or field changes. Kept Saved Views independent. Verified 94 startup tests, 155 reader and feed tests (six PostgreSQL skips), 237 Jobs regressions, 49 semantic and seven mocked PostgreSQL tests. No diagnostics on 55 changed UI TypeScript files. The full workspace check reported unrelated errors plus three since-corrected errors in tests. Live PostgreSQL and the 50,000-item timing check remain rollout blockers.
Browser acceptance passed all three cases on fresh and migrated SQLite profiles (six total). Targeted read-decision property test reran with ten passing Hypothesis examples after one failure during a mixed run. Additional 59 read/upgrade/filing checks, UI regression rerun and final diagnostics on 55 touched UI files passed. Bandit over 86 Python files found test assertions, pre-existing fixture strings, a test path and a label, with no new production finding. Worker and scanner changes preserved the 100 ms decision deadline. Regression at test_folder_recovery.py:101 still blocks rollout: a 50k rebuild hit pending, and another attempt measured a 537 ms page p95. Keep the allowlist empty. Remote provider aliases, PostgreSQL and broader CI require further validation before release.
Opened and verified draft https://github.com/rmusser01/tldw_server/pull/6129 against dev at df5d26dd54. 196 delivery, WebSub and related passes. All 97 final focused UI tests and all 13 Chromium cases passed across fresh, migrated and Items runs including two mobile reruns. Seven SQLite output and companion cases that reported FTS errors while integration was underway passed together on the committed version. The corrected group read test also passed. The official PostgreSQL module skipped 37 cases due to unavailable PostgreSQL. One broader suite stopped at its failure limit before focused reruns. The 50,000-entry timing gate, full workspace typecheck and PostgreSQL validation remain open for release. No merge or rollout performed.
PR #6129 release follow-up. Stage 1: diagnose and fix 50,000-entry recovery and p95 while keeping wall-clock, regex and query budgets intact. Stage 2: run the official AuthNZ PostgreSQL fixtures against an isolated local cluster and resolve regressions. Stage 3: resolve UI typecheck blockers, rerun release checks and update the existing draft. ADR required: no additional decision. This follow-up implements the existing ADR-376 boundaries.
Both new input retention tests and the index-plan test failed before their fixes. 53 rule tests and 71 grouping/semantic tests passed. Both 50,000-entry SQLite runs passed unchanged. Final page p95 105.52/89.51 ms and badge p95 104.88/67.85 ms with at most seven reads. Ruff and compile passed. Bandit recorded test asserts only. Live PostgreSQL fixtures and the complete UI check are running. Also addressing the CI HTTP patch guard, API import order and shared React checks.
Sub-agents fixed phase-two CI failures and the focused UI tests caught stale consent and a stale Undo action. Both now have regression coverage. Both UI typechecks passed, including strict checks for 12 additions. The Python 3.12 static checks passed for all 117 tests and both lint and typing ratchets reported no new findings. Of the PostgreSQL cases, 36 non-scale Watchlists tests and six feed-binding tests passed across the initial run and targeted reruns using the official fixtures on disposable PostgreSQL 18.7. A nested loop repeated a full article scan during first publication. Cancelled that isolated query after nine minutes and verified the revised query plan uses the owner/UID index. Rerunning the full PostgreSQL scale check.
All required GitHub checks passed on ac5852a494 in run 53044486523. First publication and replay now complete on PostgreSQL. The first warm page phase revealed a separate query plan issue. PostgreSQL executed the live joins for 50,000 rows before restricting copies to the page. EXPLAIN ANALYZE on the same 50 groups showed 3,502 ms versus 19 ms with a bounded array predicate using idx_folder_group. Limit this change to PostgreSQL detail pages and rerun both engines.
Final 50,000-entry cancellation, restart, publication and clean rebuild passed on both backends with original deadlines, p95, query count and plan assertions. After reordered arrivals and rebuild respectively, SQLite page p95 was 76.49/78.76 ms and badge p95 was 67.64/63.93 ms. PostgreSQL 18.7 measured 158.14/204.52 ms and 81.76/86.43 ms. Maximum seven reads per page. PostgreSQL now fetches the active revision once, limits lookups to requested groups for pages and small refreshes, and uses owner plus UID during cleanup. All 37 live Watchlists and six live feed-binding cases passed across focused runs, plus 90 grouping, scan and semantic cases after the final SQL change. An earlier SQLite run during concurrent work left an entry pending after a 100 ms timeout. Cause unconfirmed. Isolated reruns passed. Bandit on the 33 follow-up files only flagged test assertions. Required GitHub checks passed on ac5852a494. See https://github.com/rmusser01/tldw_server/pull/6129 for the final CI and any remaining release checks.
SQLite contention follow-up for PR #6129. Trace the timeout on the 50,000-entry rehearsal and reproduce scheduling contention. Keep the 100 ms wall deadline, 25 ms regex limit, publication and query budgets. Verify safe recovery, concurrent runs and merge checks. Requester explicitly waived the human Change summary for this PR. ADR required: no additional record. ADR-376 remains applicable because the existing evaluation, consent and recovery boundaries stay intact.
Reproduced a 100 ms timeout on a short title by blocking the Python interpreter with peer garbage collection. The historical cause remains unconfirmed. Added one worker replay from a committed checkpoint for an interrupted local literal with a full deadline off CPU and CPU below budget. The worker rechecks owner, lease and inputs. CPU overruns, repeats and missing clocks retain pending behavior. Reproduced in an isolated 50,000-entry worker with a 158 ms mid-scan pause. The worker kept the 19,000-entry checkpoint, replayed 175 comparisons and published all 25,000 groups once without reads. Two independent unchanged recovery benchmarks with simultaneous SQLite readers passed. Worst p95 across all four phases was 128.66 ms page and 76.83 ms badge with seven reads. Pytest passed all 35 worker cases and 163 other rule, scan, semantic, group and recovery cases. Python compilation, Ruff and mypy passed. Bandit only flagged test assertions. See Docs/superpowers/plans/2026-12-30-watchlists-smart-folders.md and https://github.com/rmusser01/tldw_server/pull/6129. Requester waived the human-written Change summary and requested merge through normal checks.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Integrated Watchlists Smart Folders with source read state, explicit remote consent and separate Saved Views. Fixed large-folder query performance and recovered interrupted local worker pages without accepting late results or relaxing deadlines. Live PostgreSQL, concurrent SQLite, UI and worker checks are recorded in the plan and PR. Deployment remains gated by the target installation checks.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
