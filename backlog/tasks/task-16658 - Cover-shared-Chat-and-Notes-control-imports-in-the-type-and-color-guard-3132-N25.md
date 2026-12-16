---
id: TASK-16658
title: Cover shared Chat and Notes control imports in the type and color guard (#3132
  N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The required scan omits Common components rendered from Chat and Notes. Follow their direct imports, enforce shared Button usage, and correct the controls this exposes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cover common TSX dependencies of the guarded surfaces, including relative and aliased references without treating unrelated files as Chat controls.
- [x] #2 Check shared Button class overrides alongside IconButton and fix new scale violations in the covered controls.
- [x] #3 Both client theme scans and focused UI checks pass with preserved actions and accessible names.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the current Chat and Notes scale and existing required Tailwind guard without adding a dependency or changing the CI contract. Five new checks initially failed. Following shared imports then exposed 25 off-scale sites and two missing ShareModal utilities in both clients. The shared Button now has 28/40/44px minimums, including the medium 40px step across other callers, and uses the theme large radius for rounded controls. bunx vitest run --maxWorkers=2 chat-notes-color-classes.guard.test.ts drift-rules drift-cli Button.native-props Button.primary-contrast CommandPalette. MermaidDiagramBlock MermaidPreviewDialog ScrollToLatestButton RouteErrorBoundary SelectedModelSaveFeedback GuideQuestion TutorialRunner ConnectionProblemBanner Header.share-links ChatDraftRecovery PlaygroundSendControl CharacterControlsSheet state-primitives TestCaseDesignSystem ModalFooter passed 419/419 across 30 files. Chromium with both compiled Tailwind themes at 320/390/768/1440px verified text and glyph sizes, 8px and custom 12px corners, long streaming label, retry and scroll actions, diagram zoom and close. Adjusted the small glyph line height and moved the unread dot inside the button after measuring a 1px viewport overflow. Shared lint (7014 files), strict tsc and ratchet, scoped TS, copy lint and diff checks passed. No Python changes or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Follow imports into top-level Common TSX components from shared workspace files, including lazy hosts. Check shared Button overrides, use defined share dialog utilities, and align newly covered controls with the existing theme.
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
