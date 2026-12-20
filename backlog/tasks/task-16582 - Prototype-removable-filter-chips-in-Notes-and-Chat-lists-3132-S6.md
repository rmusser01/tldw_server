---
id: TASK-16582
title: Prototype removable filter chips in Notes and Chat lists (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Surface picked Notes tags and the selected Chat type by the search controls without opening the full filter chooser. Preserve list ownership, search and default-off rollout pending usability testing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use a shared default-off flag and removable chips with localized names and keyboard focus recovery in Notes and saved Chat history.
- [x] #2 Test individual removal, hidden and empty states, and narrow layouts. Extend the usability trial notes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the current filter owners and default-off workspace trial pattern. Four initial checks failed and a later focus regression test caught remounting when results return. bunx vitest run --maxWorkers=2 NotesSidebar ServerChatList useFeatureFlags.rollout NotesListPanel.nl04 useNotesKeywords notes-filter-tokens ChatSidebar WorkspaceListDensity chat-notes-color-classes.guard.test.ts passed 346 tests across 31 files. Chrome Playwright node /private/tmp/work582/browser.cjs verified Enter, Space, forward and backward removal focus, retained search, long tags and width with web and extension styles at 320, 375, 768, 1024 and 1920 pixels using the Notes sidebar and isolated Chat filter JSX with fixture data. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint with six tests and diff checks passed. Bandit inapplicable to frontend files. Updated trial notes. Participant testing remains pending before rollout.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The default-off ff_workspaceFilterChips trial lets users remove a picked tag or reset the Chat type without clearing their search. Focus moves to an adjacent chip, then to the search or type selector. Tags required by saved filters or Inbox and tags beyond the search limit are excluded.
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
