---
id: TASK-16643
title: Expire individual Chat and Notes announcements during continuous feedback (#3132
  N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Publishing more often than every four seconds retains stale entries indefinitely. Replacing a cleared entry in one render can reuse the same DOM node and miss an additions-only announcement.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each message expires independently while later entries stay mounted at the correct priority.
- [x] #2 Clearing and republishing identical text in the same update creates a fresh addition. Clean up pending timers on unmount.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Internal lifecycle change to the existing additions-only announcement regions. Both new tests failed before implementation. The sidebar suite removed React-owned nodes before unmount causing 22 NotFoundError failures. Removed both manual body resets and used vitest.setup.ts cleanup. bunx vitest run --maxWorkers=3 LiveAnnouncer.test.tsx ChatReplyAnnouncer useAntdMessage useAntdNotification Header.share-links.integration NotesGraphWorkspace.view-mode NotesTasksWorkspace.announcements NotesManagerPage.nl05.bulk NotesManagerPage.stage16.bulk-actions NotesManagerPage.stage47.save-state-recovery NotesSaveStatus.contrast useNotesExport.keywords Playground.transcript-log.integration Sidebar.tab-conversation-actions ConnectionBanner.test ArtifactsPanel.footer app-shell.splash chat-notes-color-classes.guard passed all 230 tests across 19 files including all 48 sidebar tests. Local Chrome Playwright with React production build and MutationObserver, six actions one second apart, saw six additions per region, one local and four polite and four assertive children after the sixth action, then six removals per region and no children. This checked DOM events only, not actual screen reader speech. Shared lint on 7013 files, targeted ESLint from apps, strict and scoped TypeScript, strict ratchet and diff checks passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use one timer per active region to expire the oldest messages on their own deadlines. Keep newer nodes stable and create a distinct addition for repeated text after a clear.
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
