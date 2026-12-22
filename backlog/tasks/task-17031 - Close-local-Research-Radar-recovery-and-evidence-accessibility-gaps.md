---
id: TASK-17031
title: Close local Research Radar recovery and evidence accessibility gaps
status: Done
labels:
- research
- watchlists
dependencies:
- TASK-17030
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review the integrated rehearsal, test actual worker recovery and rollback in isolation, and prevent stale or ambiguous evidence announcements while preserving the paused pilot.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify missed-slot recovery with real workers and exercise rollback and delivery where supported
- [x] #2 Test accessible feedback and authorized evidence reopening in the Workspace dialog
- [x] #3 Record limits, verify cleanup and retain the paused worksheet unchanged
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-20-research-radar.md. ADR required: no. Proposed ADRs Docs/ADR/352-research-radar-monitoring-and-identity.md, 353-research-radar-daily-selection.md and 354-research-radar-workspace-handoff.md describe existing boundaries. No new ownership, protocol or storage decision.
Actual SQLite cron, restart, health and loopback SMTP evidence in Docs/Runbooks/research_radar_rehearsal_2026-12-21.md. Reproduced zero general delivery consumers on a Radar-only deployment and persisted work stranded on restart. Added queue capacity checks on admission and backlog recovery during enabled health sweeps. Local receiver confirmed one acceptance after a transient refusal and one separate acceptance after a cold queue restart. Health-only recovery sent nothing. Radar-off RSS ingestion succeeded once both offline transports were provided. Tests also reproduced stale quote reuse and an unnamed focused alert.
Tracker scope completed. A separate process verified one persisted task drained on restart and exactly one acceptance. All 89 focused backend and 22 UI component tests passed. The first browser navigation timed out compiling Next. Warm Chromium reruns in both modes passed direct Tab and reverse Tab with an expanded quote and denial on reopen. ESLint, fast local CI, touched-line formatting and Bandit passed (test assertions excluded). Full formatting check reports pre-existing drift in briefing_delivery.py. Servers stopped and all four pilot checksums matched.
Renumbered from TASK-16953, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed missing Radar delivery consumers on initial submission and after restart. Revalidate the passage on every disclosure and name the focused error. Local recovery, RSS rollback and SMTP receipt checks passed. No authorization to start the pilot was inferred. Keep the release held for independent A7 review, real elapsed-time and target deployment evidence.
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
