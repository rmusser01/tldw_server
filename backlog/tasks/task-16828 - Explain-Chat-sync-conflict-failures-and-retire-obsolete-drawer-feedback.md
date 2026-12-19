---
id: TASK-16828
title: Explain Chat sync conflict failures and retire obsolete drawer feedback
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply #3132 Q14 to the connected Chat sync conflict drawer, using shared recovery copy and retaining feedback only for the active scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Revoked devices and changed sync settings have plain guidance. Other errors use shared recovery without raw messages.
- [x] #2 A pending resolution cannot publish stale feedback after changing accounts. Existing close controls still work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared recovery formatter and React keyed component lifetime. bunx vitest run --maxWorkers=2 src/services/sync-v2/__tests__ server-error-message.test chat-notes-color-classes.guard passed 47 tests. Copy lint and five tests, shared hooks, strict TS, strict ratchet, scoped tsc and diff checks passed. Bandit found no Python in touched UI paths. Chrome via Playwright at 320 and 1024px verified device recovery, switching accounts during a pending Keep Both, dropping late errors and closing via Escape. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replace raw sync failures with localized guidance. Keep the drawer, outstanding feedback and client state scoped to the active account.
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
