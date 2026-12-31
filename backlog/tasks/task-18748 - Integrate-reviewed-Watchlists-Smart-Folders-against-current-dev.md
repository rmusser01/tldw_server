---
id: TASK-18748
title: Integrate reviewed Watchlists Smart Folders against current dev
status: In Progress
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
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Integrated the reviewed Smart Folders implementation on current dev without replacing Saved Views or report review. Verified the draft PR, documented migration, local-first consent and recovery, and left rollout disabled pending scale, database and CI verification.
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
