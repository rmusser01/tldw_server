---
id: TASK-18348
title: Reorder Admin UI Incidents, Monitoring, Users, and Dashboard for triage-first
  layout (NN/g Wave 2)
status: Done
labels:
- admin-ui
- ux
- nng
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 2 of Admin UI NN/g usability overhaul: triage-first /incidents with modal Create Incident and collapsed post-mortems, queue-first /monitoring with unwrapped diagnostics, table-first /users, and two-band Dashboard StatsGrid without duplicated management cards.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Incidents, Monitoring, Users, and Dashboard prioritize triage-first layouts and modal creation flows
- [x] #2 All Incidents, Monitoring, Users, and Dashboard unit tests pass on updated StatusIndicator tokens
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. UI-only layout reorganization within existing Admin UI pages. Renumbered from TASK-17904 to avoid collision with origin/dev. Bandit skipped (frontend-only changes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reordered Incidents, Monitoring, Users, and Dashboard for triage-first workflows and updated Incidents tests for semantic uncertain tokens.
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
