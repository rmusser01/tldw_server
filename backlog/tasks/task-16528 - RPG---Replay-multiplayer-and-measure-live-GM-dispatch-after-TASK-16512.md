---
id: TASK-16528
title: RPG - Replay multiplayer and measure live GM dispatch after TASK-16512
status: Done
labels:
- rpg
- webui
- uat
- postgres
dependencies:
- TASK-16512
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Measure the browser preparation steps and send-to-response time under polling and overlapping reads with the existing port 9931 model. Validate two accounts, default timeouts, PostgreSQL pool and published gameplay.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Record pre-dispatch and completion timings and check the actual model, browser settings and PostgreSQL pool.
- [x] #2 Verify shared actions, privacy, GM replies, polling, rejoin, continuation, revocation and cleanup.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Use the TASK-16512 fixture before and after changes. No new ADR needed. Exercise proposed ADR-346 and ADR-347. Plan Docs/superpowers/plans/2026-12-16-rpg-gm-dispatch.md.
Replayed with two non-admin accounts, PostgreSQL 18.7 and the existing model on 9931. Preserved 10-second requests, 120-second chat and pool maximum 20. Four updated browser sends took 5.924 to 7.841 seconds including generation. Distinguished mode cleanup in TASK-16529 from player refresh in TASK-16530. Live verification and cleanup are recorded. This evidence-only task has no Python changes. Evidence and plan results in Docs/superpowers/evidence/TASK-16528/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified two-account play, privacy, continuation, revocation and live GM single-dispatch behavior, with matched measurements and follow-up refresh tests.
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
