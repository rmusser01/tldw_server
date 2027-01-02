---
id: TASK-16495
title: RPG - Replay two accounts on port 9931 after owner startup and long GM turn
  fixes
status: Done
labels:
- rpg
- uat
- postgres
dependencies:
- TASK-16494
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Verify both fixes together using the existing llama.cpp model on port 9931 and two authenticated browser sessions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify simultaneous campaign access and play with default PostgreSQL pool size and default 10 second browser requests.
- [x] #2 Record long GM reply recovery, publication, shared state and revocation, and verify cleanup.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verification only. No new architecture decision.
The first server startup showed that Media creates sync_log before ChaCha. Include the Media-first order in TASK-16493 and verify a fresh profile before gameplay. Test 10 second browser requests with two accounts.
Two Chrome profiles verified the 10 s setting. Both first reads were under 7.03 s. Automatic GM receipt recovery took 42.464 s including 39.315 s inference. Exactly two model calls across two GM turns. All 40 concurrent reads succeeded, post and move succeeded in sequence, and continuation and revocation were verified. Pool peak 15/20 and 9332 checkouts returned. One event read had no browser status after 1.073 s. No RPG 5xx responses. Isolated services, build, logs and credentials removed, original model still available. Evidence-only task, Bandit checked with the implementation changes. Evidence and plan results in Docs/superpowers/evidence/TASK-16495/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Passed the live two-account replay with the existing model on port 9931 and default browser and pool settings. No manual GM retry required.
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
