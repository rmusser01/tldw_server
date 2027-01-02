---
id: TASK-16487
title: RPG - Replay two-account multiplayer with the default browser deadline and
  PostgreSQL pool
status: Done
labels:
- rpg
- uat
- postgres
dependencies:
- TASK-16486
references:
- Docs/superpowers/evidence/TASK-16486/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Repeat the PostgreSQL and live AI GM scenario on two fresh browser profiles. Verify the default 10-second HTTP deadline and 20-connection content pool under load.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Measure requests through both default-profile browsers and check the pool, health and server error counts.
- [x] #2 Verify rapid action and move, live narration, reconnect, continuation, privacy and revoked access.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Compare against TASK-16484. ADR required: no. Verification only.
Two Chrome profiles at 10 seconds and two companion clients used a restricted PostgreSQL 18.7 content role with the 20-slot default and a live local Qwen 2.5 0.5B GM. Both accounts polled for over five minutes. 40 of 40 burst reads succeeded. Among 170 captured browser RPG requests, only the intentional lost acknowledgment aborted. Other calls finished within 729 ms. All 8652 content checkouts returned at sample with peak 8. No pool errors, unhealthy evictions or RPG 5xx responses. The isolated run logged the same missing Evaluations file during startup on both builds. Verification only, no additional code to scan. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Confirmed recovery, rapid action and movement, live narration, reconnect, continuation, privacy and revocation at the defaults.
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
