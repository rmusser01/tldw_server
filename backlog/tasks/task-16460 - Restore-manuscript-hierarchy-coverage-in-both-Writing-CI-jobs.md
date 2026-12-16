---
id: TASK-16460
title: Restore manuscript hierarchy coverage in both Writing CI jobs
status: Done
labels:
- ci
- writing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Writing hierarchy tests from #4603 are missing from the full suite on dev. Assign the existing module once in each supported Writing database job without changing the coverage baseline or exclusions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both Linux Writing database jobs include the hierarchy test exactly once.
- [x] #2 The coverage check and the exact workflow partition contract pass.
- [x] #3 The hierarchy tests pass against SQLite and PostgreSQL.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Related work: TASK-15721.1391. No new ADR required. This restores the existing CI coverage contract without changing test policy. Reproduced on 0704084aa3a. Coverage found one unassigned test module. The workflow contract run had one failure and 90 passes.
Both Writing database job lists now include the hierarchy module. The guard reports zero new uncovered files among 6,420 without baseline changes. All 91 workflow contract tests and 25 manuscript hierarchy tests passed, including the SQLite and PostgreSQL cases. The integration check with the admin discovery change in #4690 passed 127 tests. YAML and task record only. No Python for Bandit, no documentation change or skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added the manuscript hierarchy tests from #4603 to both Linux Writing database jobs so the full suite exercises hierarchy moves, deletions, restores and sync migrations on Python 3.12 and 3.13.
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
