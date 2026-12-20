---
id: TASK-16761
title: Enforce the shared radius on Notes and Chat multiline controls (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Include native and Ant Design textareas in the control corner check while preserving flexible editor heights.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cover native and imported multiline fields without applying single-line height rules.
- [x] #2 Align affected Notes and Chat fields with the shared radius.
- [x] #3 Verify the guard and rendered composer.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This extends the existing control radius check without changing the design system.
Red test missed all three multiline corners. The corrected scan identified 14 fields. Ran apps/packages/ui node_modules/.bin/vitest run --maxWorkers=2 chat-notes-color-classes.guard drift-rules drift-cli BuddyInteraction BuddyShellPopover CompactMessage PromptDiff PromptReviewSurface SingleFieldRecipeEditor WorkspaceChatPanel CompactionPreviewModal PlaygroundSelectionSideChat ReviewAnnotationDrawer (360 passed) and apps/tldw-frontend node_modules/.bin/vitest run components/ui/__tests__/ChatComposer.test.tsx (10 passed). Chromium with stub services and real workspace components in both themes at 320 and 1440px passed 4 cases for 8px radius, 88px height, vertical resize, reading position and keyboard resume. Shared hooks, strict TypeScript, ratchet, scoped UI tsc and diff checks passed. No Python changes for Bandit. No new blockers.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Native and Ant Design multiline editors use the same corner check as other controls while retaining flexible heights. Updated 14 fields to rounded-lg.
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
