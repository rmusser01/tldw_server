---
id: TASK-16936
title: Exercise the Persona video review race at the active store read
status: Done
labels:
- tests
- persona
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The worker now reads the current review through persona_state_store. Inject a competing newer review at that read and retain the stale revision and cancellation checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify the worker refuses an older job when a newer review appears during lookup and leaves that review intact.
- [x] #2 Preserve stale revision and cancellation coverage and verify the surrounding API suite.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. ADR-149 governs reviewed Persona video packs. No new decision is needed for a test-only change. Plan to reproduce on dev, patch the active lookup and verify the interruption cases and API suite.
Verified on dev at 2d889eb3534. The old fixture failed to inject the newer review. All three interruption cases and all 93 Persona visuals API tests passed with the store read patched. The existing assertions still require the stale job to fail, the newer review to survive and cancellation to leave no review. No documentation changes or skips.
Renumbered for #5933 because the Research Workspace task in #5934 was committed first with the same number. The Persona regression test is unchanged.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Inject the competing review at the store lookup used by the worker and read back the committed revision with the original bound method. Production behavior stays unchanged.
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
