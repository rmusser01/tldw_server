---
id: TASK-16843
title: Announce Chat sidebar, organization, artifact and compact message outcomes
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Route remaining static Chat toasts through the shared announcing message wrapper. Keep export and account checks intact.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Announce errors assertively and successes and warnings politely without repeating existing export announcements.
- [x] #2 Preserve stale operation checks, visible feedback and action behavior across sidebar, folders, tags, connection, artifacts and compact messages.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing live announcer and clipboard utility. bunx vitest run --maxWorkers=1 ArtifactsPanel Sidebar.tab-conversation-actions Sidebar.coordinator Sidebar.ownership Sidebar.recent-chats BulkHistoryOrganization FolderPickerModal ConnectionBanner ServerChatList CompactMessage useBulkChatOperations useAntdMessage LiveAnnouncer passed 205 tests in 16 files. Three submenu lookups failed under load in the concurrent run. Both affected files passed 96 tests serially before the full serial run. Shared UI lint, strict TS, strict ratchet, scoped TS, copy lint and five copy tests, git diff --check passed. Bandit found no Python in touched paths. Playwright in Chrome at 320 and 1024 verified one assertive failure for unavailable clipboard and one polite confirmation after a successful retry.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat history and organization actions, connection recovery, compact deletion and artifacts now announce toast outcomes. Undo and export keep one announcement each. Missing clipboard support no longer reports a successful copy.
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
