---
id: TASK-16502
title: RPG - Verify session poll continuity during live two-account GM replay on port
  9931
status: Done
labels:
- rpg
- webui
- uat
- postgres
dependencies:
- TASK-16501
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replay with the existing model on 9931, default 10-second Chrome request timeout and default PostgreSQL pool. Correlate Chrome session polls and API responses at player writes and GM recovery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify both polling paths with live Chrome instrumentation and check post-write state through rejoin and revocation.
- [x] #2 Verify AI GM recovery, continuation, journal and pool health and remove the isolated fixtures.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Replay of the existing explicit party projection and linked roleplay flow from proposed ADR-346 and ADR-347.
Following Docs/superpowers/plans/2026-12-16-rpg-session-poll-refresh.md. Fresh database initialized before readiness and two non-admin accounts connected. Both first campaign requests returned 200 within 3.83 s, subsequent reads within 1.80 s. No artificial delay or timeout or pool overrides.
No session poll cancellations across 114 Chrome session GETs over five minutes. The action overlapped a poll, the GM receipt fell between polls, and manual refresh during both live polls returned 200 on the old and new reads. The GM callback overlap was covered by the controlled regression. Six journal reads and 40 burst reads passed. Two inferences on port 9931, one automatic receipt replay, rejoin, continuation and revocation passed. Default Chrome setting 10 s, pool peak 13/20 and 11911 checkouts and returns. Original model still available. Temporary services, build and profile removed. Evidence only, no Python source for Bandit. Evidence and plan results in Docs/superpowers/evidence/TASK-16502/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed both Chrome profiles with no canceled session GETs. The separate completion POST timed out as expected and recovered automatically. The evidence report consolidates the temporary implementation plan.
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
