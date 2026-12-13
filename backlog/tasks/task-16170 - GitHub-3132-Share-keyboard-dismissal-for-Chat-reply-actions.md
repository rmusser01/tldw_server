---
id: TASK-16170
title: 'GitHub #3132: Share keyboard dismissal for Chat reply actions'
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
Use the shared menu dismissal behavior in the assistant reply's More actions menu. Restore focus to the trigger before the browser handles Tab so the user can continue with one keypress in either direction.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Tab and Shift+Tab dismiss the assistant reply menu and reach the adjacent control from the trigger.
- [x] #2 Escape dismisses the menu and restores focus to its trigger.
- [x] #3 Arrow navigation, action selection, and disabled action explanations retain their current behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Both menu implementations use the existing keyboard dismissal rules. Sequence: reproduce the extra Tab, use common dismissal logic, then verify native focus movement and existing action behavior.
Based on remote dev bb6ffbec43. Both regression cases and the Chromium baseline reproduced Tab stopping on the trigger. All 45 tests passed across eight suites. Chromium verified one keypress to reach the adjacent control in both Tab directions, plus focus return on Escape and Reply at 360 px and 900 px. Scoped ESLint, the design scan, and git diff --check passed. The shared UI type check reproduced the 32 existing diagnostics on dev. Bandit is inapplicable to this TypeScript change.
The mounted WebUI and side-panel Chat regressions also pass. They check that Tab remains available to the browser after focus returns to the trigger. Chromium covers the resulting focus movement.
Rebased #4496 onto 8083fc1fcb. Verified Tab, Shift+Tab and Escape dismissal, trigger focus return, and checkbox navigation in the shared menu. Two older-reply tests failed after dev made the hidden Copy button keyboard focusable. Applied the same focus regression check as #4446 and verified all 98 tests across three suites plus scoped ESLint. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The assistant reply menu and shared menu button use the same keyboard dismissal rules. Tab and Shift+Tab close the reply menu and continue from the trigger in one press. Escape closes it and returns focus. Existing arrow navigation and disabled action explanations use their original controls.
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
