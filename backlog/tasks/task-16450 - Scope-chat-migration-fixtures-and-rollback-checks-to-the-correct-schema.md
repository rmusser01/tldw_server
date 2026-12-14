---
id: TASK-16450
title: Scope chat migration fixtures and rollback checks to the correct schema
status: Done
labels:
- tests
- database
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat, document generation and manuscripts share a version table. Unscoped reads can inspect a different schema and a simulated upgrade currently rewrites unrelated versions. Older conversation fixtures also omit two additive columns.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check only the chat marker in migration and rollback tests and preserve unrelated marker values.
- [x] #2 Compare complete migrated rows with explicit pinned_at and scope_epoch defaults and retain the existing receipt and rollback assertions.
- [x] #3 Verify the affected migration tests on SQLite and PostgreSQL without changing runtime behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #5358 review exposed failures on dev. Test-only plan. Reproduce the five-module failures, scope marker reads and fixture writes and explicitly verify new columns, then exercise both backends. ADR required: no. Docs/ADR/114-chat-document-storage-version.md describes independent document storage versioning. No schema or runtime policy change.
On dev fa2f9e3b76, reproduce the unfiltered version query, v69 fixture and historical conversation row mismatches. Keep full row, receipt, identity, trigger and rollback checks.
Same seed 2972679964, five migration modules on SQLite and PostgreSQL. On fa2f9e3b76 there were 6 failures and 37 passes. All 43 passed after the test repair with no skips. Existing receipt, identity, trigger, permission and rollback assertions remain. Black on changed lines, Ruff, compilation, scoped test-quality comparison and task ID checks passed. Bandit delta was one test assertion. The existing B608 uses a fixed test table list. No runtime or documentation change.
Repair PR https://github.com/rmusser01/tldw_server/pull/5376. All 15 task ID and format tests passed after the test commit cb88008bfc.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Nine marker reads now select the chat schema explicitly. The legacy v69 fixture updates only that row and checks its neighbors. Complete conversation snapshots include the new unpinned and initial scope defaults on upgrade and reopen.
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
