---
id: TASK-16586
title: Share one density control across server and on-device Chat history (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
All results renders both lists. Lift the default-off list density trial to the sidebar so the same keyboard control adjusts both sources.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One opt-in compact rows button controls both lists together and on their own. Hide it for folders and collapsed history.
- [x] #2 Keep selection, search, excerpts, keyboard focus and touch targets intact. Verify both client styles and document the trial.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing default-off density trial now keeps its state at the common sidebar owner. Two regression tests failed on the missing shared button and absent compact spacing. bunx vitest run --maxWorkers=2 ChatSidebar ServerChatList LocalChatList NotesListPanel NotesSidebar useFeatureFlags.rollout WorkspaceListDensity chat-notes-color-classes.guard.test.ts passed 407 tests in 45 files including actual server rows. Playwright Chrome node /private/tmp/work586/browser.cjs passed 10 cases using the sidebar, on-device list, simulated data and a server list stub with WebUI and extension styles at 320, 375, 768, 1024 and 1920px. Initial fixture lacked route exports, then immediate height reads reported 60 instead of 68 and 0 instead of 8. Used real route helpers and measured after fonts and two animation frames for stable before, compact and restored bounds. Keyboard, source switching, eight pixel change, 44px touch minimum and Folders visibility passed. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
One optional Compact rows control applies across server and on-device Chat history. Folders and collapsed history hide the control. The trial remains off pending usability sessions.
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
