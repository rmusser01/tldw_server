---
id: TASK-17030
title: Run isolated Research Radar worker and accessibility rehearsal
status: Done
labels:
- research
- watchlists
dependencies:
- TASK-16946
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review ccce154610a, exercise real timer and workers with temporary accounts and controlled transports, and record the accessibility and deployment results without changing the paused pilot.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Inspect recent changes and verify timer, queue, worker and persisted outputs
- [x] #2 Exercise browser accessibility and record unresolved sign-off limits
- [x] #3 Document results and remove temporary processes while preserving pilot files
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan Docs/superpowers/plans/2026-12-20-research-radar.md. ADR required: no. ADRs 352-354 and 095 cover the existing design. This is an isolated qualification exercise.
Ran ccce154610a in two private SQLite exports with live Uvicorn startup, recurring leader, dedicated Scheduler workers, health loop and Jobs SDK. One 19:01 UTC slot per mode delivered three works, four observations and one completed fixture extraction. Both applications exited cleanly. Updated Docs/Runbooks/research_radar_candidate_checks.md to check effective Jobs paths and distinguish manual baselines from scheduled receipts. Added Escape, selection retention and reverse tab assertions in research-radar.spec.ts. Both local browser modes passed. VoiceOver restored off. Speech, native focus after expansion and independent A7 sign-off remain open. See Docs/Runbooks/research_radar_rehearsal_2026-12-21.md.
152 backend passes plus 8 Docker skips. The 56-test PostgreSQL-enabled rerun covered all skips and passed. 22 component cases, both browser modes, ESLint, fast CI, diff checks and Python Bandit with test assertions excluded passed. All four loopback ports closed. All four pilot hashes match. No production code changed.
Renumbered from TASK-16952, which other branches also use. Commits before 2026-12-22 use the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Recorded the integrated local run and strengthened the keyboard regression checks. Both scheduled workers persisted evidence and each Jobs worker completed one card. Keep rollout on hold pending the native screen-reader review, deployment recovery, delivery and elapsed-time checks. Enrollment and live collection remain paused.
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
