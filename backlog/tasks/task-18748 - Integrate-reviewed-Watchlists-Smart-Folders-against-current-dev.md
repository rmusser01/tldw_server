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
