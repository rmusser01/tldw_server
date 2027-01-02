---
id: TASK-16664
title: Use shared toolbar sizes in Chat context and composition panels (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Chat panel actions use 36px targets with mixed corner sizes, including on phones. Adopt the existing Chat and Notes toolbar tokens across the shared panel styles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Text, clear and collapse actions use shared type and corner tokens and remain keyboard operable.
- [x] #2 Touch and narrow viewports get 44px targets while desktop uses the 32px scale.
- [x] #3 Long labels wrap inside a narrow panel.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Shared panel styles adopt the existing toolbar sizing policy. Three initial control tests failed on 36px targets. The existing caption assertion was updated to check that the action inherits the control font. bunx vitest run --maxWorkers=1 PlaygroundContextRail.first-slice PlaygroundCompositionPreview.test PlaygroundAssistantContext.test CharacterChatSessionsPanel PlaygroundRuntimeInspector.first-slice chat-notes-color-classes.guard.test passed 110 tests in 7 files. Chromium with the composition preview and panel action styles verified 32px desktop, 44px narrow and touch targets, 13px labels, 8px corners, keyboard toggles and a wrapped long label within 260px across both Tailwind configurations. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the shared toolbar scale for text and icon controls in Chat panels. Keep long labels flexible and give icon-only actions square touch targets.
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
