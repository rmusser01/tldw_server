---
id: TASK-16802
title: Share accessible Chat Tools popovers across the full page and side panel
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address #3132 N24 by giving mixed-control Chat Tools popovers a named dialog, keyboard entry, safe dismissal and labelled controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both Tools triggers expose a named dialog, move focus inside on open, and return focus on Escape while respecting nested controls.
- [x] #2 Side panel switches and fields have accessible names, and outside interaction keeps its focus.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing Ant Design Popover and dialog convention with shared focus and dismissal behavior for mixed form controls.
Two red tests reproduced incorrect roles. Ran vitest run ControlRow.chat-handoff PlaygroundToolsPopover.voice-availability ControlRow.role-play-handoff ControlRow.system-prompt-override Playground.horizon0c-layout-a11y composer-toolbar-size-tokens composer-one-name-one-home (63 passed). Scoped ESLint passed after separating the trigger ref. Strict project tsc and component type checks passed. Chrome at 375 and 1280px verified dialog entry, Tab, named switches, nested Select Escape, focus return and outside focus. Scoped Bandit found zero Python lines. No documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both Chat Tools popovers now identify as dialogs, label their controls and share focus management. Nested pickers get first use of Escape. Outside clicks and Quick ingest retain focus.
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
