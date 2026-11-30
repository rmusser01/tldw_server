---
id: TASK-15871
title: Recover failed model discovery from Companion Home
status: In Progress
labels:
- webui
- companion
- reliability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding TASK-15723.124. Dev already distinguishes authoritative empty catalogs from pending requests and transport failures. Companion Home still gives an uncached failure no visible message or retry action. Keep the existing shared model catalog, preserve the configured and offline states, and let the user retry in place.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A failed uncached connected lookup shows a clear message and a keyboard-accessible Retry without setup instructions.
- [ ] #2 A retry uses the shared query. Populated recovery clears the error, a genuinely empty result shows setup, and disconnected or demo states offer their existing guidance.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reuses the model authority and query adopted in 9e39483e3e and 839d7a04ee. Existing implementation and test coverage support the earlier pending and successful empty cases. No new architecture decision is needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
