---
id: TASK-16455
title: Preserve Chat edits during an interrupted tool-state load
status: Done
labels:
- frontend
- chat
- review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review of #5483 reproduced a typed instruction being replaced by older stored text after a transient failure. Switching chats also left a pending retry reading the old chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Merge edits made during recovery with untouched stored fields without writing defaults over unread data.
- [x] #2 Stop a scheduled retry after switching chats and cover both behaviors in tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR https://github.com/rmusser01/tldw_server/pull/5483. Follow Task 6 of Docs/Design/plans/2026-12-14-chat-composer-tools-deferred-minors.md. No new ADR needed. This preserves the existing per-chat storage and ownership model. Two failing regression cases on ce830dfcfe, with all 130 tests in the 13 changed suites passing before adding them.
Tested a slow initial read, two retry delays, exhaustion, chat switches, a second edit during persistence and global selection writes. Preserved both #3071 tests, with no change to its armed branch. 168 tests passed on #5483 with the repair. In a local merge trial with #3071 at 9d99da1845, 1,320 passed across 25 suites after reconciling useChatToolState and usePromptPersistence. ESLint and copy checks passed. Bandit found no Python in the TypeScript scope. All 33 UI type errors match dev byte for byte. Owner approval to queue is separate. No change to storage format or the existing warning-only behavior on persistent failure.
Renumbered the unpublished #5483 review task because the translation work in #4328 already holds TASK-16454. Include resolution of the Tools help and accessibility conflict after #4217 and retain the owner hold.
Merged the #4217 help and description into a separately named tool choice group inside the Model tools row. Reuse the saved roleplay predicate for Compare, Tools and send availability. This clears the one-line overage under ADR-325 without raising the ceiling. All 796 cases passed in 57 suites. The full WebUI project compiled before the final predicate reuse. The #5126 integration passed shared lint over 6,892 files. No Python files changed. The PR owner hold remains.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Isolate the new chat before paint, retain edits during loading and retry, and save recovered changes only after a successful read. Stop retries on navigation. A saved chat no longer writes over the stored draft prompt.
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
