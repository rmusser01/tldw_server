---
id: TASK-16504
title: RPG - Replay multiplayer with the default pool and existing GM after workspace
  test stabilization
status: Done
labels:
- rpg
- webui
- uat
- postgres
dependencies:
- TASK-16503
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Rerun two-account gameplay in Chrome with PostgreSQL, default request timeout and pool size and the existing model on 9931.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify linked GM generation, session polls, movement, continuation and revocation.
- [x] #2 Capture browser and pool results and remove only isolated fixtures.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Validation of existing RPG boundaries.
Plan Docs/superpowers/plans/2026-12-16-rpg-cold-workspace-tests.md. All 142 tests passed while the clean Next build compiled. Real PostgreSQL 18.7 in an isolated multi-user profile with 20-connection content maximum. The model at 9931 matched via loopback. First authenticated campaign reads returned HTTP 200 in 3.894 and 3.744 seconds.
Two non-admin Chrome profiles at 10 seconds and PostgreSQL 18.7 at 20 connections. All 143 measured RPG requests returned 200 before revocation, including 108 session reads and six journal pages. The browser recovered the saved GM response after 29.128 s without duplicate inference. Verified movement, overlap, reload, permissions, encounter state, continuation and revocation. Pool peak 12, all 9375 checkouts returned. Removed isolated services and scratch files, verified 9931 remained up. Bandit does not apply to this evidence-only task. Evidence and plan results in Docs/superpowers/evidence/TASK-16504/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Passed the two-account replay with the existing model and default browser and pool settings. Documented the six-test investigation, cold compilation run, request observations and GM recovery.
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
