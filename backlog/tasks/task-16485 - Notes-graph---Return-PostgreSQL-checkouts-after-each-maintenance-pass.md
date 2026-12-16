---
id: TASK-16485
title: Notes graph - Return PostgreSQL checkouts after each maintenance pass
status: Done
labels:
- notes-graph
- postgres
- bug
references:
- Docs/superpowers/evidence/TASK-16482/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16482 traced unreleased content connections to get_projection_status in run_notes_graph_projection_maintenance_once. The worker processes cached owner handles on long-lived executor threads. Bound checkout lifetime to each pass.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise successful and exceptional maintenance against the real PostgreSQL pool with the worker thread still alive.
- [x] #2 Return the checkout on each exit without affecting other owners, PostgreSQL projection work or SQLite behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found while investigating TASK-16482. ADR required: no. Apply Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md at the existing maintenance entry point.
Both PostgreSQL cases failed before the fix with 1 get and 0 returns while the executor was alive. Both passed with @owns_chacha_checkouts(independent=True) on the synchronous maintenance entry point. The pool and HTTP behavior are unchanged.
All three worker tests and eight maintenance integration cases passed, including both real PostgreSQL regression cases. All 275 RPG tests passed. Ruff lint and format and Bandit passed with B101 excluded only in the test file. TASK-16484 verified 325 maintenance checkouts and returns while serving real requests. No worker test skipped.
Final verification passed all 53 targeted tests, including 16 legacy PostgreSQL checkout cases. The first wider run hit a 300-second pytest limit during full app import. The same suite passed with a 900-second test runner limit. No server or pool timeout was changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A dedicated ChaCha operation now owns every bounded owner pass. It returns the checkout before the executor thread exits on success and on error, preserving the shared database handle.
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
