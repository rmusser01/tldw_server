---
id: TASK-15975
title: tests/AuthNZ_SQLite runs at least 30 percent faster
status: Done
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
- [x] #1 tests/AuthNZ_SQLite runs at least 30 percent faster locally with the job's command, measured before (warm) and after on the same machine, or the shortfall and its reason are recorded here
- [x] #2 Migration tests still build their own databases
- [x] #3 The profile that chose the levers (migration replay seconds, hashing seconds, wall time) is in the notes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-12-01 with the account-lock burn-down clients pull request. The plan's Task 7 has the profile-first procedure, the decision rule and the two levers.
Profile that chose the levers (2026-12-03, one machine, the job's command without the coverage plugin, quiet run: 805 passed, 1220 s): app shutdown (TestClient exit, 200 calls) 199 s, 16.3 %; schema creation (DatabasePool.initialize, 937 calls) 125 s, 10.2 %, of it migration replay (apply_authnz_migrations, 710 calls) 112 s, 9.1 %; app start (200 calls) 100 s, 8.2 %; password hashing and verifying 26.7 s, 2.2 %. Slowest phases: three teardowns of 20.5 to 21.0 s, four 10.4 s busy-response tests (by design), one 15 s first app import.
The plan's rule: the template database needs the migration replay to be at least a third of the run and the largest cost; cheaper Argon2 needs hashing to be at least a tenth. Neither held: 9.1 % and 2.2 % in the quiet run; in four runs under load the migration replay was 16 to 20 % and schema creation 18 to 23 %, both under a third. Neither lever was built. Criterion 2 holds unchanged: every test builds its schema as before.
Two fixed waits were found instead. (1) An idle chatbooks worker slept its whole poll interval before it looked at the stop event, so every app shutdown waited up to 1 s, about 0.5 s on average. Fixed in a local commit that was not pushed, and measured with it (app shutdown across the suite, 199 calls, base to branch, two rounds in which the branch ran first: 184.4 s to 83.1 s and 178.9 s to 75.7 s). Before the pull request was opened, dev got the same mechanism from the backend performance work on 2026-12-03 (TASK-15181, PR #4043: _wait_for_backoff_or_stop in services/core_jobs_worker.py; the commit is of 2026-12-02, and dev's version adds an idle backoff as well), so this task's pull request does not carry it; dev's version was not measured across the directory. (2) A fixture, stop_own_audit_services in tests/AuthNZ_SQLite/conftest.py, asked for by three tests. A test that writes an audit event itself creates the audit service on the test's loop; the app's shutdown could stop it only by asking that loop, which was blocked in the client's exit: two 10 s timeouts per test. Measured on dev of 2026-12-04 (c5cb2a47cd): the three teardowns 20.2, 20.1 and 20.1 s, each under 0.2 s with the fixture; the three tests 80.2 s, 21.4 s with it.
Shortfall against criterion 1, and its reason: the two changes remove about 160 s of fixed waits per run (about 100 s of worker wait, 60 s of teardown timeouts): 13 to 14 % of the quiet 1160 to 1220 s run, 7 % of a loaded 2200 s run. Not 30 %. The fixture's own part, the 60 s, is about 5 % of a quiet run and 3 % of a loaded one. The rest of the time is schema creation and app start, which the plan's rule did not qualify. Whole-suite time on the machine varied by more than the gain: base 2157 s and 1570 s, branch 2212 s and 1715 s in the two rounds while other work ran; schema creation alone took 513, 392, 351 and 284 s for the same 935 calls.
With the coverage plugin (the job's exact command): not measured. One run was started and was stopped when the disk filled with other work's data. The waits removed are wall-clock sleeps, so the saving in seconds is the same under coverage and its share of the longer job is smaller: a derived statement, not a measured one.
If more is wanted: schema creation (10 to 23 % of the run, depending on load; the migration replay inside it 9 to 20 %) and app start (8 to 14 %) are what is left. Both need a machine that runs nothing else for a before and after. No task is filed for them: the rule that would justify the template did not hold.
Verification (local; pull requests to dev run static checks only): the three tests pass with and without the fixture; tests/AuthNZ_SQLite/test_account_lock_admin_sqlite.py and test_account_unlock_sqlite.py pass on the branch (36 passed). No application code in the pull request, so no security scan (test files only). No documentation changes: nothing documented describes these tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The suite did not get 30 % faster. About 160 s of fixed waits are gone, 7 to 14 % of a run: about 100 s through a worker change that reached dev by another pull request (TASK-15181), and 60 s (3 to 5 % of a run) through a fixture for three tests in this one. The profile showed that neither planned lever (template database, cheaper Argon2) met its rule, so neither was built; the shortfall and its reason are in the notes, as criterion 1 allows.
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
