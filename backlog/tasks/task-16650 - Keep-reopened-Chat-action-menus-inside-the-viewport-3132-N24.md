---
id: TASK-16650
title: Keep reopened Chat action menus inside the viewport (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Investigate why the header More actions menu leaves keyboard shortcuts outside the viewport after dismissing Pages. Exercise the real shared menu in Chromium.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reopen and select menu actions at desktop and phone widths.
- [x] #2 Keep keyboard and focus behavior covered.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing reduced-motion dropdown fix. Measured the dropdown in Chromium at -9000px under reduced motion, 56px with normal motion and 56px with transition-property disabled. Fixed phone position 106px. playwright test e2e/smoke/chat-header-calm.spec.ts --grep 'calm header' --project=chromium --workers=1 --retries=0 passed 4/4 with Home and Chat warm, including axe, full viewport, keyboard and click assertions. MenuButton 13/13 and tailwind-semantic-tokens.guard 3/3 passed in Vitest. Shared hooks, strict tsc and strict ratchet passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Turn off transitions on action menu containers under reduced motion so Ant measures the popup at the intended coordinates. Assert the entire menu fits on desktop and phone.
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
