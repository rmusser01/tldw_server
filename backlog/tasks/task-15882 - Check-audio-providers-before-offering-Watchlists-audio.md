---
id: TASK-15882
title: Check audio providers before offering Watchlists audio
status: Done
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Watchlists offers audio briefings when no speech provider can produce them, so the user finds out after the run. From TASK-15695.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Audio options say when no speech provider is ready and link to the fix
- [x] #2 An unknown provider state does not block audio
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reuses useTldwAudioStatus in the setup wizard and monitor form. It informs and does not block, because a sample test already guards activation. Verified live with a forced unhealthy state.
Renumbered from TASK-15722, which dev also assigned.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Audio options say when no speech provider is ready and link to speech settings.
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
