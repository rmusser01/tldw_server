---
id: TASK-16884
title: Connect both Chat model picker dialogs and restore logical Tab order (#3132
  N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Model selectors expose a menu even though their popup also contains search and sorting. WebUI Tab from Help currently jumps to the document boundary. Connect triggers to named dialogs and return keyboard navigation to the adjacent controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both model selectors expose a dialog relationship while open, with named model results. Keep search, sort and model keyboard behavior.
- [x] #2 Tab from the final WebUI control and Shift+Tab from the start leave the picker in logical order. Verify with and without catalog controls and in Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing nonmodal picker pattern and shared keyboard utilities. Five red cases before changes. bunx vitest run --maxWorkers=2 form.model-validation ChatModelSelectorDropdown ModelSelect.explicit-selection useModelPickerOpenRequests menu-keyboard AssistantSelect.behavior Sidepanel/Chat/__tests__/CharacterSelect PlaygroundModelCatalogControls chat-notes-color-classes.guard.test.ts passed 253 tests in 15 files. Playwright Chrome mounted the real pickers with seeded model data at 320/375/768/1024/1920. Verified open dialog IDs, labelled menus, arrows, Escape, forward Tab through the controls to the next button, Shift+Tab to the trigger including the selected All models radio, and Enter selection for WebUI with and without catalog controls and the side panel. Shared hooks, scoped and strict TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed. No live provider or manual screen reader.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give both Chat model selectors a named dialog and results menu. Keep keyboard users in logical composer order when leaving the popup.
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
