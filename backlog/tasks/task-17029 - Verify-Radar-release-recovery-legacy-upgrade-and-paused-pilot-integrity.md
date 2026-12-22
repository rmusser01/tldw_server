---
id: TASK-17029
title: Verify Radar release recovery, legacy upgrade and paused pilot integrity
status: Done
labels:
- research
- watchlists
dependencies:
- TASK-17028
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review the Phase 4 rehearsal against the PRD, exercise upgrade, crash and source readiness paths locally, and improve pilot safeguards without activating collection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise a legacy catalog and a real collection process interruption with offline providers
- [x] #2 Check Workspace processing, operator evidence and remaining accessibility and deployment limits
- [x] #3 Harden the paused pilot against false evidence and verify no private records changed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Docs/superpowers/plans/2026-12-20-research-radar.md. ADR required: no. Apply Docs/ADR/352-research-radar-monitoring-and-identity.md, 353 and 354, plus ADR-021. Existing deployment, storage and worker boundaries remain in effect.
Review found that seed data postdates the candidate schema, the source status worker only inspects readiness, and aggregate assessment can accidentally accept measurements from a paused folder. Rehearse the real upgrade and mid-page process exit, verify retrieval independently, and protect the prepared pilot without rewriting it.
Docs/Runbooks/research_radar_rehearsal_2026-12-21.md records the pre-Radar upgrade and cold restore, hard exit mid-arXiv transaction with exact 3/4 recovery, duplicate-free next day and two successful persisted MiniLM retrieval probes. Scheduler timing and fleet-level indexing are still unverified. Found and reproduced cancellation when the optional analysis flag was omitted. Fixed the storage default and added interrupted-page and two-day outage cases. Standalone aggregate reports are now distinguished from reconciled worksheet reports. No live activity.
A5 crash after Workspace commit and before receipt recovered the same IDs on both retries at simulated +48 h, with a foreign claim refused. A6 loopback SMTP accepted one message for three delivery calls. No external sends. 58 focused cases passed. Wider run 178 passed, 13 skipped for unavailable PostgreSQL in the sandbox. All 13 passed separately with repository Docker fixtures. Ruff, Bandit and fast local CI passed. Four private pilot file checksums unchanged. Test deployment removed. Live slots, real 48-hour return, integrated worker and target checks, manual accessibility acceptance, and consent remain open. Chroma emitted a destructor warning at interpreter shutdown after successful retrieval.
Renumbered from TASK-16945, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified isolated upgrade, restore, fault recovery, persisted retrieval and SMTP replay. Fixed omitted analysis cancellation, added A2 and A3 regressions and required complete local records to reconcile measured worksheets. Shared rollout remains on hold. Pilot remains paused.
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
