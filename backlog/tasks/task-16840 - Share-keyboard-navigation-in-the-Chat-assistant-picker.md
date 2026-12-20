---
id: TASK-16840
title: Share keyboard navigation in the Chat assistant picker
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
For #3132 N24, improve keyboard and screen reader access in AssistantSelect, used by WebUI Role Play setup and the side-panel controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Picker instances expose distinct tab and panel associations and keyboard tab switching without changing the assistant.
- [x] #2 Search and matching results share arrow navigation, bypass unavailable choices and retain selection, favorite and Escape behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified that WebUI imports the legacy CharacterSelect but mounts AssistantSelect for Role Play setup. Target the mounted component.
ADR required: no. Shares existing picker keyboard utilities and toolbar tokens. bunx vitest run --maxWorkers=2 AssistantSelect CharacterControlsSheet CharacterSelect RolePlaySetupDrawer menu-keyboard character-picker-surface form.model-validation ChatModelSelectorDropdown ModelSelect.explicit-selection passed 377 tests. Shared hooks, strict and scoped TS, strict ratchet, copy lint and five tests, diff checks passed. Bandit found no Python in touched paths. Mounted Chrome with fixture data passed at 320 and 1024 including arrows, tab switching, filtering, selection, Escape and Tab exit from the final control. Both model pickers passed at those widths plus 1024 touch.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The shared Chat assistant picker links each instance to its own panels, supports arrow and Home/End navigation, and lets Tab continue from the trigger on exit. Search and persona actions share navigation with the side panel.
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
