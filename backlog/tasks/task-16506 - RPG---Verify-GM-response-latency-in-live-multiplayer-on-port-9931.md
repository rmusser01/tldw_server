---
id: TASK-16506
title: RPG - Verify GM response latency in live multiplayer on port 9931
status: Done
labels:
- rpg
- webui
- uat
- postgres
dependencies:
- TASK-16505
- TASK-16507
- TASK-16508
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replay two-account gameplay after TASK-16505 and capture actual model, browser and pool timings. Keep the existing endpoint and default browser timeout and pool size.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check GM response time, inference and publication counts and all ordinary browser requests with two real accounts.
- [x] #2 Verify permissions, movement, rejoin, continuation and revocation and clean up only the isolated services.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Prepared an isolated PostgreSQL profile for the linked comparison and archived the diagnostic campaign before playing. During concurrent builds and backend tests a setup auth/me took 14.329 s. Its follow-up returned 200 in 0.779 s. Separate setup load from the measured replay. Plan Docs/superpowers/plans/2026-12-16-rpg-gm-inference.md. ADR required: no, runtime verification.
After the inference and prompt fixes the 8.705 s opening request succeeded, but the second turn exceeded 10 s due to prompt processing. Recovered once. Replay again after the routing fix with a fresh campaign and browser profiles.
The final run used a new campaign and two new Chrome profiles at the existing 10 s ordinary and 120 s chat settings. Three inputs, three model calls, three original saved receipts. The browser took 12.626 and 18.587 s. 121 session reads completed, 40 concurrent reads succeeded, and revocation, private reply, paging and continuation passed. The pool peaked at 13 of 20 with 15824 checkouts and returns. No new Bandit findings. Stopped the test profiles, API, WebUI and container and verified the model remained on port 9931. TASK-16509 tracks the remaining model prompt latency. Evidence and plan results in Docs/superpowers/evidence/TASK-16506/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The default two-account playthrough completed without a canceled session poll, duplicate generation or GM timeout. Model prompt processing can still take longer than ten seconds.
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
