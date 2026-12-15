---
id: TASK-16357
title: 'GitHub #3132: Use shared typography in the Chat phone Focus bar'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4959
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 typography to the phone Focus header. Keep the chat title visible alongside a wrapping Exit focus action and the existing touch targets.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The chat title and Exit focus label use shared body and caption typography. All three actions keep 44 px minimum touch targets.
- [x] #2 Long Exit focus labels wrap without pushing the title or the other actions off the narrow bar.
- [x] #3 Verify the normal and short phone layouts, keyboard focus, opening and closing the chat list, New saved chat, and Exit focus.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-151 governs adaptive Chat layout. The Focus bar presentation follows that decision and the CO-01/CO-N1 review. Base a97effb9ced29c2e3d2615c32c97702c02f2d559.
The phone Focus bar uses shared body and caption typography. The Exit focus action can use up to 45 percent of the bar, which gives its label room to wrap and reserves space for the title and 44 px controls. The adaptive layout follows the existing decision. [ADR-151](../../Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md).

The 320 px Chrome fixture reproduced overflow and a squeezed-out title before the update. Chrome checks passed at 320×450 and 390×760 in both themes, with additional short-phone and temporary-chat checks. The fixture exercised label wrapping, contrast, keyboard focus, the chat list, and navigation with mock handlers.

All five focused Focus tests and scoped ESLint passed. Four phone fixtures now select Focus explicitly because Cockpit is the default on dev. The wider run passed 50 of 59 tests. Its nine failures in cockpit rails, MCP availability, regeneration, and readiness matched the names and error messages on the dev baseline. The UI type checker reports the same 32 diagnostics as dev. Bandit completed on the touched scope and reported zero Python lines. The shared test patches from PRs #4240, #4636, #4729, and #4821 apply cleanly. The requester waived the human change summary.
Rebased for publication on dev at ceffbe2d16aed63babbd3f5bd8c44cc54cae9904. All five Focus cases and scoped ESLint passed on the rebased branch.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
