---
id: TASK-16651
title: Verify in-chat search after large transcript reload (#3132)
status: Done
labels:
- frontend
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise keyboard search in a 20001-message history after reload, preserving the browser Find shortcut inside the composer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep the 20001-message fixture and existing invariants.
- [x] #2 Exercise navigation and editing in the full-tip transcript.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Two runs failed with page.evaluate: Target crashed while exporting messages or projections. Switched from readStore.getAll over Playwright to browser-side projection checks and a digest of unchanged fixture rows. Legacy review passed, but two full-tip scenarios failed on legacy-19999, element not found. Waiting for the first rendered row exposed Target crashed while Loading selected history. Stop changing test timing. Compare history capture, transcript installation and review rendering under a browser allocation profile.
ADR required: no. Uses the existing shortcut behavior. The serialization hypothesis was disproved. The page crashed even without exporting large arrays. TASK-16652 fixed the allocation issue, and this test retains all original database comparisons. A subsequent timeout showed Message input active after reload, so the shortcut now starts on the accessible search button and verifies textbox focus. playwright test e2e/workflows/chat-history-selection.spec.ts --grep 20001-row --project=chromium --workers=1 --retries=0 passed 3/3 in 51s. Scoped extension tsc with Chrome and ES2023 passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified all rows, keyboard search, save and cancel in large transcripts including bubble mode. Kept the full fixture and database assertions.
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
