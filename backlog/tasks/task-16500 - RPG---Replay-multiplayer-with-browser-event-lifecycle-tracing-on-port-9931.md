---
id: TASK-16500
title: RPG - Replay multiplayer with browser event lifecycle tracing on port 9931
status: Done
labels:
- rpg
- uat
- postgres
dependencies:
- TASK-16499
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Verify the journal fix with two non-admin Chrome profiles, PostgreSQL and the existing model on port 9931 using default settings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Capture browser request, response, failure and timing evidence for ordinary RPG reads, including journal refresh after writes.
- [x] #2 Verify multiplayer actions, AI GM recovery, authorization, continuation, and pool health and clean up the isolated profile.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verification only, no new architecture decision.
Plan Docs/superpowers/plans/2026-12-16-rpg-journal-refresh.md, stages 1 and 2 passed. ADR assessment: execution of the current RPG workflow only, no architecture change or new ADR. Two non-admin Chrome profiles confirmed 10 seconds. Fresh PostgreSQL 18.7, content pool max 20, model 9931. Removed the probe-only delay before creating a separate campaign.
Both Chrome profiles used the default 10 s deadline. Seven journal GETs returned 200, including older and newer pages. The two generated turns used the existing 9931 model. One automatic receipt replay, no duplicate inference. Concurrent reads 40/40. PostgreSQL content pool peak 13/20, 15114 gets and returns with no errors. Continuation and revocation verified. Cold Next development navigation exceeded the CLI wait on two occasions but both pages loaded. TASK-16501 records two successful session poll replacements. No Python code changed and Bandit skipped TSX. Temporary services and profile removed. Original model still running. Evidence and plan results in Docs/superpowers/evidence/TASK-16500/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed the two-account campaign, confirmed journal freshness, GM receipt recovery, rejoin and permission changes using unchanged browser and pool defaults. The evidence report supersedes the temporary plan.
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
