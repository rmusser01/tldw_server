---
id: TASK-16837
title: Use shared type and control sizes for Chat model options
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
For #3132 N25, align provider and capability metadata, status badges and favorite controls in both model pickers. Preserve keyboard and pointer selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Model option labels use the shared type scale and badges wrap at narrow widths.
- [x] #2 Both favorite actions use responsive shared targets and remain independent of model selection.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses established toolbar and type tokens. bunx vitest run --maxWorkers=2 useModelSelector character-model-selection form.model-validation ChatModelSelectorDropdown ModelSelect.explicit-selection useModelPickerOpenRequests menu-keyboard passed 164 tests. Shared hooks, strict and scoped TS, strict ratchet, copy lint and its five tests, diff checks passed. Bandit found no Python in touched paths. Mounted Chrome verified both pickers at 320 and 1024 with desktop and touch targets, 12px and 16px captions, no horizontal overflow, and keyboard focus across favorite regrouping.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both model pickers share a responsive favorite button and retain focus when a row moves. Capability and status badges use caption typography and wrap long text.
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
