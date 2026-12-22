---
id: TASK-17028
title: Rehearse Phase 4 locally and prepare the paused Research Radar pilot
status: Done
labels:
- research
- watchlists
dependencies:
- TASK-17027
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Run isolated local deployment checks with temporary accounts in both auth modes. Prepare the 30-day pilot without consent, search choices, live collection or provider traffic.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Rehearse authenticated Radar API behavior, isolation, restart and rollback with disposable storage
- [x] #2 Prepare a private 30-day pilot kit that stays paused with missing consent and no live schedule
- [x] #3 Record observed outcomes and outstanding manual and deployment checks in the operator plan
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Docs/superpowers/plans/2026-12-20-research-radar.md. ADR required: no. Reuse proposed Docs/ADR/352-research-radar-monitoring-and-identity.md, ADRs 353 and 354 and existing AuthNZ. No new production authority, queue, permissions or persistence.
User selected a private local deployment with temporary accounts, and a paused pilot pending consent and scope. Prepare isolated catalogs and test real credentials, restart, owner boundaries and rollback. Prepare an inert daily worksheet and verify the handoff to the existing offline assessment. No production changes or live provider calls.
Candidate f5a6dbeffd4. See Docs/Runbooks/research_radar_rehearsal_2026-12-21.md. Two incomplete source exports lacked MCP and profile packages. Corrected the isolated export and launched the full API on loopback with fresh SQLite catalogs and actual bearer and API key checks. Replayed after abrupt termination. Role removal, consent-free isolation and rollback verified. Workspace text and citations ready with chunking pending. Stopped servers and removed test credentials and data. Local worksheet verified 0700, ignored, 30 blank days, no approvals. Pilot tests red before command then 23 passed. 73 Watchlists tests passed and the one skipped PostgreSQL case passed separately using the project Docker fixture. Ruff, Bandit (B101 excluded for tests) and fast local CI passed. No live schedules, provider calls or paid work. Full production upgrade, indexing, daily slots, assistive tech and consent remain pending.
Renumbered from TASK-16944, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Rehearsed the Phase 4 API in both auth modes with synthetic evidence and temporary accounts. Verified replay across a process crash and disabled-mode rollback. Prepared a private 30-day pilot with no start date or live activity.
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
