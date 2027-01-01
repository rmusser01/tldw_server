---
id: TASK-45.44.13.23
title: Migrate Linked Chatbooks errors to design-system Alert
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remove the two LinkedChatbooks Alert findings tracked by https://github.com/rmusser01/tldw_server/issues/1670. Preserve error text, preview behavior, and recipient account isolation. Keep SharedWithMe workspace changes in their separate PR.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the canonical error Alert for the linked library list and preview failures.
- [x] #2 Cover both rendered error messages and preserve the preview and recipient-switch regression tests.
- [x] #3 Verify only the two LinkedChatbooks findings were removed without editing the baseline.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Linked Chatbooks now renders the shared error Alert for list and preview errors. The displayed messages, alert roles, queries, preview controls, and account-change handling are unchanged. The separate SharedWithMe workspace work was left untouched.

Both new alert assertions failed on the original AntD components and passed after migration. All 71 focused Linked Chatbooks, Shared With Me, sharing-auth and guard tests passed. Changed-file ESLint and git diff --check passed.

The full guard removed exactly the two LinkedChatbooks findings (62 to 60 repo-wide and 5 to 3 in the long-tail area). It still exits 1 for other findings. The 21 active exceptions and 16 stale rows are unchanged.

TypeScript matched the 32 diagnostics on dev, with none in the changed files. Bandit skipped because no Python files changed.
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
