---
id: TASK-15684
title: 'PostgreSQL AuthNZ tests: the app''s background pollers can recreate the pool
  under a running test'
status: Done
labels:
- authnz
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seen once while verifying the account lock (TASK-15679): the lock_db fixture's ensure_authnz_core_tables_pg returned False on the first PostgreSQL run of a session and never again. The likely cause is one of the app's background pollers recreating the AuthNZ pool on another event loop while the fixture is setting the schema up. Not reproduced since, so this task starts with finding the trigger.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The fixture or the app's test mode keeps pollers off the pool during a test
- [x] #2 The PostgreSQL account-lock tests pass 20 consecutive fresh-process runs (what matters is a fresh pytest process, whose first OpenAPI build stretches startup; a PostgreSQL restart changes nothing)
- [x] #3 The trigger is identified: the app's provider-override refresh service calls get_db_pool() on the app's loop every 5 seconds, which closes the pool a fixture or test holds on the test loop; the first test of a process is exposed because the first OpenAPI build stretches startup onto the service's second tick
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-01: criteria 1 and 3 reworded with what was found (they are now the last two; the old criterion 2 is the first). Caught in a kept log during the verification of the burn-down server PR, then named by a traced run at a 0.2 second refresh interval: recreate and close events by task llm-provider-overrides-refresh-service on the app's loop, each right after the fixture took the pool. Not the deferred heavy startup, which had finished 6 seconds earlier.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
isolated_test_environment (tests/AuthNZ/conftest.py) stops the app's provider-override refresh service on the app's loop once the test app is up, and puts back the healthy override store that never expires, so neither the periodic refresh nor a read's recovery asks for the AuthNZ pool on the app's loop while a test holds one on the test loop. test_isolated_database_teardown.py pins both. The lock fixture's assertion says what state the pool was in. No application code changes.
Tests: Twenty consecutive fresh-process runs of tests/AuthNZ/integration/test_account_lock_postgres.py on the final fixture all passed (68 tests each, about 3.6 minutes a run), after 8 of 8 on the fixture's first version. A traced run with the refresh interval at 0.2 seconds showed the service recreating and closing the pool before the fix, and passed with no event from it after. Local runs (CI on a pull request to dev runs no test suite). Full runs on dev 35f50512d5: tests/AuthNZ_SQLite 805 passed; PostgreSQL, every test file that uses the changed fixture (tests/AuthNZ/integration, tests/AuthNZ_Postgres and 12 files elsewhere) 1208 passed and 27 skipped, the two skipped Claims files 57 passed with RUN_JOBS=1, tests/Jobs 4146 passed, tests/MCP_unified and tests/Resource_Governance 1624 passed; AuthNZ unit, Admin and Utils 5953 passed, with 6 failures and 1 error that are dev's own; lint, Docs and the Backlog format ratchet 808 passed; frontend: shared UI 11096 passed, web app 37825 passed, admin-ui 800 passed, and every failing frontend test also fails on plain dev (compared by name). After the rebase onto dev bed3886c14: the Python tests this change touches 93 passed on SQLite and 71 on PostgreSQL (the lock module among them); lint and Docs 806 passed, with 2 ratchet failures that plain dev has too; the frontend test files this change touches and the Settings and Admin folders pass, except two timing-sensitive files that fail under machine load and pass 6 of 6 on plain dev and on the branch when run alternately. The pull request lists every run.
Documentation: ADR 104 (Consequences), the design document.
Known limits: a request through the test client still moves the pool to the app's loop, so a test that keeps a pool object across its own request holds a closed one; suites that start the app without this fixture keep the periodic service. Follow-up TASK-15976.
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
