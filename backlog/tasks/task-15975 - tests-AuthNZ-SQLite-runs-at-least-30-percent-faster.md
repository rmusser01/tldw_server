---
id: TASK-15975
title: tests/AuthNZ_SQLite runs at least 30 percent faster
status: To Do
labels:
- authnz
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The AuthNZ coverage job (coverage-required.yml, authnz-coverage, 45 minutes) took 15 to 41 minutes in its last twelve runs before pull requests to dev stopped running it (ADR-106); it still gates a release. The limit stays; the directory's tests get faster: a migrated template database when the migration replay dominates, cheaper Argon2 settings in tests when hashing is at least a tenth of the time, measured with the job's own command. Planned as Task 7 of Docs/superpowers/plans/2026-11-29-account-lock-burndown-clients.md and moved out of that plan's pull request: the template lever changes how every AuthNZ SQLite test builds its schema, and the before and after need a machine that runs nothing else.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 tests/AuthNZ_SQLite runs at least 30 percent faster locally with the job's command, measured before (warm) and after on the same machine, or the shortfall and its reason are recorded here
- [ ] #2 Migration tests still build their own databases
- [ ] #3 The profile that chose the levers (migration replay seconds, hashing seconds, wall time) is in the notes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-12-01 with the account-lock burn-down clients pull request. The plan's Task 7 has the profile-first procedure, the decision rule and the two levers.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
