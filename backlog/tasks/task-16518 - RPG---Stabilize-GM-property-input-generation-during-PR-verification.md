---
id: TASK-16518
title: RPG - Stabilize GM property input generation during PR verification
status: Done
labels:
- rpg
- tests
dependencies:
- TASK-16509
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 392-case integration run on PR 5832 failed only the slow-input Hypothesis health check for the new GM property. Its exact seed passed alone. Use directly sampled input characters to cover JSON and multilingual actions under parallel load.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Retain the 30 generated histories, 2–12 turns, action data invariants and Hypothesis health checks.
- [x] #2 Verify the reported seed and rerun the combined PR test scope.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Test generation only. PR https://github.com/rmusser01/tldw_server/pull/5832.
PR 5832 combined run passed 391 of 392 cases. The isolated exact seed passed 7 of 7. Test directly sampled characters with the same alphabet and bounds, plus a fixed example for control characters, quotes and multilingual text. No health check suppression.
The seven prompt tests passed with the reported seed 68128280076453741320248057158197364859. All 392 PostgreSQL search, saved-roleplay and RPG tests passed in the combined run after this change. The test retains the original bounds, direct character alphabet, 30 generated histories and active Hypothesis health checks. Scoped Ruff and Bandit passed. PR https://github.com/rmusser01/tldw_server/pull/5832.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Draw action characters directly and include an explicit escaping example so the property tests the saved data without relying on string selection across a large imported application.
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
