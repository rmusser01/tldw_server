---
id: TASK-17732
title: Recover Research Radar quietly after a long downtime
status: Done
labels:
- research-radar
- follow-up
dependencies:
- TASK-17731
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a long downtime Radar replays every missed day, one per minute, before today's briefing. A monitor in an archived Watchlist can log a deferred warning every minute while another monitor of the same owner has work. Watchlists appear as bare numbers in the paper search selector.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After several missed days, older slots are recorded as missed and only the latest is collected, without losing papers
- [x] #2 A monitor in an archived Watchlist logs no repeated warning and recovers when restored
- [x] #3 The paper search selector names the Watchlist
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-352 already asks for one record per slot and bounded recovery. Skipping older slots keeps both, and collection still starts at the provider watermark.
Health checks record every due slot but the latest as missed in one fenced write, then submit one check. A slot whose check is queued or running keeps its 15-minute lease. A complete check clears the missed notice, which nothing cleared before.
A gap longer than one window, or a topic that reaches its record limit, needs further daily checks.
Monitors in an archived or deleted Watchlist, or with an inactive job, are left out of the sweep until restored.
PRD acceptance A3 now asks for one catch-up for the whole gap instead of one per day.
The user moved this into PR 5965 on 2026-12-26. A review of the merge found that a 24-hour grace skipped each missed slot just as it became recoverable, so collection stopped. The grace is now capped at 1320 minutes (22 hours), below the 23 hours between two slots when clocks go forward. The missed notice no longer asks for a manual check while a catch-up is pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
After a downtime, Radar records the older days as missed and runs one check for the whole gap. Archived Watchlists are skipped quietly and recover when restored. The paper search selector shows Watchlist names.
Verification: all Radar suites 540 passed, including the PostgreSQL store; Research, scheduler and Workflows 2,948 passed; other Watchlists 1,259 passed with 4 failures that also fail on clean dev (test_legacy_for_user_still_initializes_storage, test_output_with_broken_template and two in test_opml_complete_export); ingestion and Collections 954 passed with 2 failures under machine load that pass when run alone. Bandit and the blocking static suite pass.
The UI run had 140 passes and one timeout in ResearchRadarRanking, which passed alone (21 of 21).
Browser check: Chromium against the synthetic rehearsal server, at 1280 and 390 pixels wide. The Briefing tab of a Watchlist with two searches lists "maize · Research" and "wheat · Research". The page always has one Watchlist selected, so that is where users see the selector. The dropdown arrow covered the end of the name, so the Radar dropdowns now reserve room for it. All 136 Radar UI tests pass after that change.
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
