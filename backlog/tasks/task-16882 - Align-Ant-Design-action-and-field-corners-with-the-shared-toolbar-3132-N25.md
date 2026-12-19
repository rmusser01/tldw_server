---
id: TASK-16882
title: Align Ant Design action and field corners with the shared toolbar (#3132 N25)
status: Done
labels:
- frontend
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both frontend shells use the same theme builder. Match the native toolbar radius for Ant Design buttons, inputs, selects and grouped actions across sizes without changing the global surface shape scale.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the active theme large radius for rectangular controls in all standard and compact sizes, including custom shape values.
- [x] #2 Verify real rendered geometry, grouped edges and theme switching. Keep non-control radii, focus colors and control heights intact.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Both shells use the existing theme builder. Component overrides reference the same radius as the toolbar without changing the global radius scale. Four red tests before implementation. bunx vitest run --maxWorkers=2 src/themes/__tests__ ChatHeader NotesEditorHeader CompareToggle PlaygroundSendControl chat-notes-color-classes.guard.test.ts passed 379 tests across 28 files. Playwright Chrome at 320 and 1280 with the real ConfigProvider compared six Ant controls and three sizes with the parent commit in light/dark and default/comfortable/compact modes. Original 2/6/8px corners now match the theme large radius (8px, 12px and 0 tested), joined edges stay flat, heights match baseline including small compact fields at 22px. Shared hooks, scoped and strict TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed. Component fixture without a live server.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the shared toolbar corner radius on Ant Design buttons, text and number inputs, selects, radio buttons and segmented controls in both clients. This applies across pages using the shared theme.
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
