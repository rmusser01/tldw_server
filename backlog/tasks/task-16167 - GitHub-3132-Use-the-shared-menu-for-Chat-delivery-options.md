---
id: TASK-16167
title: 'GitHub #3132: Use the shared menu for Chat delivery options'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the existing menu trigger on the Chat page and in the extension side panel. Give each setting a checked menu role so keyboard and screen reader users can change delivery options without focusing a checkbox nested inside another interactive row. Keep the existing labels, settings, and delivery actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chat and the side panel expose the labeled delivery options menu and the current checked state of each setting.
- [x] #2 Keyboard users can reach and activate the settings, dismiss the menu, and continue from its trigger without submitting a message.
- [x] #3 Chat retains its delivery choices and disabled conditions, and the side panel retains the existing send, Search & Context, and OCR settings.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Both composers adopt the existing shared menu convention with the original settings and callbacks. Scope and sequence: add keyboard regression coverage on both surfaces, migrate the controls, then verify shared focus behavior and preserve the existing commands.
Based on remote dev abf356d739. The new tests reproduced the missing named menu in both composers. All 91 tests across 12 suites passed. Chromium verified visible checked state, Enter, Space, arrow navigation, forward and reverse Tab, Escape, and selection of the Queue delivery action without submitting a message at 360 and 900 px. Scoped ESLint, the design scan, and git diff --check passed. The shared UI TypeScript check reproduced the same 32 diagnostics as dev. Bandit is inapplicable to this TypeScript change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat and the extension side panel use the shared menu for delivery options. Settings expose their checked state on the menu item itself and support Enter and Space. The menu restores focus after selection or Escape and lets Tab advance. The existing settings and agent delivery actions use their original callbacks.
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
