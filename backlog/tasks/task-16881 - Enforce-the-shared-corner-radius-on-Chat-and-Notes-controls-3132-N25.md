---
id: TASK-16881
title: Enforce the shared corner radius on Chat and Notes controls (#3132 N25)
status: Done
labels:
- frontend
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the theme radius with an 8px default across native Chat and Notes actions. Extend the existing CI guard while retaining status indicators and joined edges.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Detect mismatched native control radii in shared UI and client code. Leave decorative and status elements alone.
- [x] #2 Migrate affected controls and verify both clients, theme overrides, action behavior and status styling.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the existing toolbar and border tokens, respecting custom theme geometry. Red fixture and scan identified 383 distinct sites across 130 files. Compared files before and after excluding radius utilities, reviewed the four token or conditional changes individually. bunx vitest run --maxWorkers=2 drift-rules drift-report Chat/composer/__tests__ ChatHeader NotesEditorHeader NotesStudio TaskChecklistToggle ModeSelector TemporaryChatBadge ConnectionStatus CompareToggle PlaygroundSendControl CharacterControlsSheet MessageActionsBar ServerChatList.history-ux ChatDraftRecovery PlaygroundComposerNotices WorkspaceTitle FeedbackButtons chat-notes-color-classes.guard.test.ts passed 906 tests in 57 files. Shared hooks (6994 files), strict TS, ratchet, scoped TS including the WebUI @web alias, copy lint and 5 tests, diff checks passed. Playwright Chrome with real Chat and Notes controls in a seeded fixture and both WebUI and extension Tailwind builds at 320/375/768/1024/1920 verified 8px default, 12px custom radius, status and round Send shapes, keyboard, focus and touch. No Python changes. Guard covers statically resolved native controls, not third-party rendered DOM. No live server.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Apply the shared control radius to native actions, inputs and selectors. Retain circular avatar and radial Send shapes, joined control edges and explicit status chips. Extend the required CI guard and include shared Workspace controls.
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
