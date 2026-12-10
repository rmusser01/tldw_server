---
id: TASK-15979
title: Share keyboard-accessible action menus across Chat and Notes
status: Done
labels:
- frontend
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://www.w3.org/WAI/ARIA/apg/patterns/menu-button/
- https://github.com/rmusser01/tldw_server/pull/3763
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the MenuButton slice of N24 in GitHub #3132. Put the compact Chat header More actions menu and the Notes list Export menu on one accessible Ant Design dropdown primitive.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both controls expose a named menu trigger with the actual expanded state and a link to the displayed menu.
- [x] #2 Enter and Space open the menu and place focus on its first available action. Existing arrow navigation stays usable. Escape returns focus and Tab continues from the trigger.
- [x] #3 Existing Chat actions, Notes export formats and disabled export behavior still work. Cover both integrations and the shared keyboard behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This reuses the existing Ant Design menu and focus utility for two shared frontend call sites in the design described by #3132. It introduces no new dependency or cross-surface ownership rule.
Plan: (1) reproduce the Notes keyboard activation failure using the actual export control. (2) Extract cancellable menu focus and trigger semantics into an Ant Design MenuButton, then migrate Chat More actions and Notes Export. (3) Verify native keyboard navigation, focus return and action dispatch with package tests and Chromium, then review and commit.
Verification: 78 focused Vitest tests in six files passed with real dropdowns. Chromium verified Notes CSV selection by keyboard, focus retention during export and Tab to Cancel export at 390 and 1440 pixels. Chromium also verified Tab and Shift+Tab around the portaled menu and one nested action per Enter press with focus returned to the closed trigger. Scoped ESLint, diff check and Bandit passed. The full shared typecheck reports the two existing Watchlists test diagnostics. The wider WebUI smoke timed out on the off-screen theme action in both the updated and dev desktop header replays. The independent notification-copy PR and this change merge cleanly at the file level.
Renumbered from duplicate TASK-15726 on origin/dev (ADR-084).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added a shared Ant Design MenuButton and used it for Chat More actions and Notes Export. It exposes menu state, focuses the first enabled action on open, returns focus on Escape and action selection, and preserves normal Tab order. During Notes export the trigger stays focusable while repeat activation is disabled.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
