---
id: TASK-16169
title: 'GitHub #3132: Use the shared menu for the Chat image provider'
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
Move the default image provider choice in Chat Tools to the shared keyboard menu. Expose the saved choice separately from keyboard focus and preserve the existing provider options and default setting.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The default image provider opens a named menu from the keyboard, focuses its first option, and supports arrow navigation and focus return.
- [x] #2 The current provider is exposed as current while keyboard focus can move between choices.
- [x] #3 Choosing another provider or None updates the same default setting and label.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The Chat composition tools adopt the existing shared menu convention while the image backend hook retains ownership of the setting.
Based on remote dev f9caec1912. The initial regression test reproduced an unnamed popup. All 84 tests passed across seven suites. Chromium verified arrow navigation, current selection, Enter, Tab in both directions, Escape, choosing None, and persistence across reload at 360 px and 900 px. The trigger uses the shared click and keyboard activation behavior. Scoped ESLint, the design scan, and git diff --check passed. The shared UI type check reproduced the 32 existing diagnostics on dev. Bandit is inapplicable to this TypeScript change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat Tools uses the shared keyboard menu to choose an image provider. The saved provider remains marked as current as keyboard focus moves. Selecting a provider or None updates the existing default setting and the displayed label.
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
