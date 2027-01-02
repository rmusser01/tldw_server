---
id: TASK-16631
title: Verify workspace landmarks, skip links and edge widths in Notes and Chat (#3132
  S6)
status: Done
labels:
- chat
- notes
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Protect the one h1 and main requirement, keyboard access and horizontal fit across WebUI workspace trials including 320 and 1920 px.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Assert one accessible level-one heading and main per route and keyboard skip navigation in the WebUI.
- [x] #2 Verify horizontal fit from 320 to 1920 px in light and dark themes. Fix any confirmed regressions in these checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses workspace landmarks and shared sizing tokens. Chromium initially measured Notes results overflow of 20 px and Chat toolbar overflow of 7 px at 320 px. ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 --timeout=120000 passed all 7 on a local WebUI with mocked API fixtures. Verified both themes, page and panel widths at 320, 390, 768, 1024, 1440 and 1920 px, one accessible h1 and main per route, and narrow keyboard skip targets. bunx vitest run --maxWorkers=2 NotesListPanel NotesSidebar ComposerToolbar composer-toolbar-size-tokens WorkspaceFrame chat-notes-color-classes.guard passed 235 tests across 34 files. Shared lint, strict and scoped TypeScript, strict ratchet, copy lint and 11 tests and git diff --check passed. No Python changes for Bandit. Participant and listening checks remain external.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Let Notes results actions wrap and give the Chat shortcut hint room to move to its own line. Guard workspace landmarks, skip links and panel overflow in Chromium.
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
