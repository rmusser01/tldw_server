---
id: TASK-16834
title: Respect shared typography in Chat selector menu densities
status: Done
labels:
- frontend
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The #3132 N25 drift scan found hard-coded pixel sizes on the menu density rules used by Chat model, prompt and character menus, and the compact panel input. Use named roles so custom theme sizes apply.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Compact and comfortable menus follow the shared caption and body settings, with group labels at least caption size under the default theme.
- [x] #2 The compact panel input uses the shared control role, and both WebUI and extension stylesheets compile and render the density rules.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing type roles and theme variables. bunx vitest run --maxWorkers=2 antd-theme.accessibility ModelSelect CharacterSelect PromptSelect drift-tokens chat-notes-color-classes.guard passed 475 tests after two red theme cases. Rechecked all 149 theme checks after adding a utility to the compile fixture. Shared hooks, strict TS, strict ratchet, scoped tsc, copy lint with five tests and diff checks passed. Bandit found no Python in touched paths. Mounted Ant Design Dropdown in Chrome via Playwright with both compiled stylesheets. All eight default/custom and compact/comfortable cases passed, including Escape. Full drift scan complete with zero arbitrary font size findings in tailwind-shared.css.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Apply shared theme sizes to menu items, submenu labels and group titles. Raise compact group labels from 11px to the default 12px caption and use the shared control size for compact inputs.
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
