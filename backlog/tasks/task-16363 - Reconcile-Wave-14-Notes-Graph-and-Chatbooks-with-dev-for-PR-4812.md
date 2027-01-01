---
id: TASK-16363
title: Reconcile Wave 14 Notes Graph and Chatbooks with dev for PR 4812
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
GitHub evicted #4812 for a fingerprint conflict. Rebase the reviewed work without losing newer APIs or note behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Rebase on dev with source changes and generated API files consistent.
- [x] #2 Verify Notes Graph, Notes and Chatbooks changes, review remaining limitations and run Bandit.
- [x] #3 Keep imports of distinct images separate while skipping exact replays, and place new title queries in the conversation store.
- [x] #4 Limit legacy title-only conflict detection to the current owner and preserve same-owner handling.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This repairs generated artifacts under Docs/ADR/069-frontend-api-contract-package.md and follows Docs/Development/CI_REQUIRED_GATES.md. No new architecture or API policy. Plan: replay the commits from ed38af4b75, export the API contract at generated conflicts, check final artifacts and run focused tests before returning the PR to the queue. See Docs/Development/2026-11-12-ux-burndown/wave14-log.md and https://github.com/rmusser01/tldw_server/pull/4812.
Review follow-up on #4812: the role/text-only match can skip an archive containing different images. Reproduce with same-size attachments, compare persisted image content when matching and retest both database backends. This is a local correctness fix under decision 42. No new persistence or architecture rule.
Test that the title-only fallback for legacy chats also respects the importing owner on both supported databases.
The cross-owner legacy regression failed on SQLite (sqlite3.Row.get) and PostgreSQL (skipped the other owner). Reuse the scoped store for this path.
Replayed 27 commits onto 9e02e0f581 and regenerated conflicting OpenAPI fingerprints. Both contract checks passed. Reviewed range-diff and verified 104 UI tests, scoped ESLint and git diff --check. The pre-fix Wave 14 backend run passed 578 tests and skipped three cases where the eraser is SQLite-only. Final Chatbooks verification passed 170 cases, including SQLite and PostgreSQL regressions for image changes, exact replays and cross-owner title collisions. Bandit found the same four B608 findings as the base across the changed application modules. No new Ruff issues. Existing constraints include the 20-candidate re-import window and the separate Sync follow-ups recorded in the Wave 14 log.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reconciled the Wave 14 API snapshot with dev and preserved distinct image-bearing chats during import. Legacy title matching now uses only the importing owner’s live conversations. No new migration or API policy.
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
