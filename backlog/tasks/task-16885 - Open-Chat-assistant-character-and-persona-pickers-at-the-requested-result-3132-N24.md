---
id: TASK-16885
title: Open Chat assistant, character and persona pickers at the requested result
  (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Model selectors already support opening on the first or last enabled result. The assistant and side panel character pickers lack the trigger binding and setup actions surround character results.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Unmodified ArrowDown and ArrowUp focus the first and last available result, skipping setup, retry and favorites. Fall back to search for no results.
- [x] #2 Preserve normal search opening, Escape focus recovery, selection and embedded or externally launched picker behavior. Cover both clients with tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends existing shared picker focus utilities. bunx vitest run --maxWorkers=2 form.model-validation ChatModelSelectorDropdown ModelSelect.explicit-selection useModelPickerOpenRequests menu-keyboard AssistantSelect.behavior Sidepanel/Chat/__tests__/CharacterSelect PlaygroundModelCatalogControls chat-notes-color-classes.guard.test.ts passed 260 tests after seven red regressions. Playwright Chrome fixture checks passed on both clients at 320, 375, 768, 1024 and 1920 px for opening, Escape, selection and focus return. Shared hooks (0 failures), strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python changes. No live server.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat assistant and side panel character and persona pickers now open on the first or last available result with arrow keys. Setup and favorite controls are skipped. Normal opening and empty lists focus search.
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
