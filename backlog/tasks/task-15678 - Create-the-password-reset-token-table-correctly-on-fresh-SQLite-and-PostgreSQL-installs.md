---
id: TASK-15678
title: Create the password-reset token table correctly on fresh SQLite and PostgreSQL
  installs
status: Done
labels:
- authnz
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On a fresh install forgot-password cannot store a token. The packaged SQLite schema creates password_reset_tokens without the token_hash column the code reads and writes, and no PostgreSQL DDL creates the table at all. Found while building the account lock: a take-back replaces the password with one nobody knows, so the owner then needs forgot-password to set a new one, and until this lands only an administrator can give a taken-back account a password. The account-lock SQLite tests carry a test-only helper (repair_reset_tokens_table in tests/AuthNZ_SQLite/_account_lock_fixtures.py) that adds the column so they can exercise the reset path. Land before the account-lock WebUI (PR 3b).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On a fresh SQLite install, forgot-password stores a token and reset-password redeems it, proven by an integration test that does not repair the table first
- [x] #2 On a fresh PostgreSQL install the same holds, proven by a PostgreSQL integration test
- [x] #3 An existing install is upgraded by a migration on both backends
- [x] #4 The test-only repair_reset_tokens_table helper is deleted and the account-lock tests pass without it
- [x] #5 After a take-back the owner sets a new password through forgot-password, proven by a test
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
SQLite detail: the packaged schema creates the table with a token column, and migration 011's ADD COLUMN token_hash TEXT UNIQUE fails silently because SQLite cannot add a UNIQUE column. The test helper rebuilds the table as migration 011 meant it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The packaged SQLite schema now creates password_reset_tokens with token_hash and ip_address; SQLite migration 110 rebuilds a table that lacks token_hash (its rows could never be redeemed and are dropped); PostgreSQL creates the table at startup, and the serving catalog refuses a non-owner start until it exists with its columns, keys and a unique token_hash. AC1: test_forgot_and_reset_password_work_on_a_fresh_sqlite_install. AC2: test_forgot_and_reset_password_work_on_postgres_pg and test_reset_token_table_is_created_by_the_startup_ensure_pg (ran, not skipped). AC3: the four migration-110 tests in test_password_reset_sqlite.py, and on PostgreSQL the startup ensure plus test_nonowner_serving_refuses_missing_password_reset_tokens. AC4: repair_reset_tokens_table is deleted and the lock suites pass on the real schema. AC5: test_owner_sets_a_new_password_through_forgot_password_after_a_take_back. Before upgrading: an owner-migrated PostgreSQL store must create the table and grant the API role first; the statements are in the CHANGELOG. Left open: a SQLite table that has token_hash but another defect is not rebuilt; the catalog accepts timestamp without time zone (TASK-15685 criterion 15); two concurrent redemptions of one link on PostgreSQL (TASK-15685 criterion 14). Local runs on the final tree (macOS, SQLite and a local PostgreSQL container, one pytest process at a time; CI on a dev pull request runs static checks only, ADR-106): the 16 changed test files in one process 456 passed; tests/AuthNZ_SQLite 719 passed; the PostgreSQL set (account lock, runtime schema, session cap, sessions repo, test_auth_*, forgot-password flow, tests/AuthNZ_Postgres) 394 passed, none skipped; AuthNZ unit and federation 3995 passed, 1 skipped (installed aiosqlite has no InterfaceError); tests/UserProfile and tests/Admin 1615 passed, 3 failed (pg_dump not on PATH, backup-restore tests this change does not touch); tests/Docs and tests/lint 663 passed. Test-quality triage, OpenAPI check and shard coverage pass. Bandit is not installed locally and was not run.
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
