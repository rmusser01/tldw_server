---
id: TASK-18480
title: Choose one AuthNZ database in single-user mode with a PostgreSQL DATABASE_URL
status: In Progress
labels:
- authnz
- database
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In single-user mode with a PostgreSQL DATABASE_URL and TLDW_USER_DB_BACKEND unset, DatabasePool ignores the URL and uses SQLite Databases/users.db, while AuthDatabaseConfig (RBAC permission checks, JWT refresh roles, Audio Studio media tickets), AuthNZ initialize, run_migrations, and admin backup and restore act on the PostgreSQL URL. Follow-up to TASK-13260.83, found during TASK-18040. The documented rule in Docs/Architecture/database-layer.md stays: single-user mode ignores a non-SQLite URL unless TLDW_USER_DB_BACKEND selects PostgreSQL.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 AuthDatabaseConfig chooses the same backend and SQLite file as DatabasePool for every combination of auth mode, TLDW_USER_DB_BACKEND and URL kind, proven in a subprocess without pytest-mode shortcuts.
- [x] #2 AuthNZ initialize and run_migrations set up the SQLite file the pool uses when the PostgreSQL URL is ignored, and still use PostgreSQL when it is explicitly selected.
- [x] #3 Admin backup and restore of the authnz dataset target the database the pool uses.
- [x] #4 Before and after results, a real single-user server start and an independent review are recorded.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/Architecture/database-layer.md already sets the rule (single-user mode ignores a non-SQLite DATABASE_URL unless TLDW_USER_DB_BACKEND selects PostgreSQL); this work makes the code follow it.

Cause: AuthDatabaseConfig, AuthNZ initialize and run_migrations, admin authnz backup and restore, registration, the startup report and the setup wizard each read the raw DATABASE_URL, while DatabasePool ignored it. They now use the pool's own rule and its SQLite path parser.

Before, on dev: 8 failed and 14 passed in test_database_runtime_selection.py. Six of the ten combinations of auth mode, setting and URL disagreed. initialize exited 1, and an authnz backup was a dump of the ignored PostgreSQL database.

After: 25 of 25 pass in that file on the code merged with dev after PR 6035. 617 of 617 pass for the backup, bundle, data-ops, shared config, AuthNZ backend and wizard tests, run before that merge.

Real server, single-user, ignored PostgreSQL URL, on the merged code: initialize exits 0 on Databases/users.db, health is 200, the admin has the full permission list, and the authnz backup is a SQLite file with the admin account. The ignored database gets no account tables. The PostgreSQL password is in none of the server's log files.

Independent review: Opus, five rounds including the merge. All findings are fixed except one accepted minor: TEST_MODE in the default env file can make the wizard's db command report the wrong check for another deployment. It writes nothing there.

Left out: the Docker provider-key guard (TASK-18481), and stores other than the accounts database that read DATABASE_URL themselves. Older and also on dev: outside initialize, an unsupported URL such as mysql:// in multi-user mode is opened as a SQLite file name.

PRs 6065 and 6070 change the same files. After they land, merge dev: keep this selection and path code, and pass logged and reported paths through redact_sqlite_path and redact_connection_url.
A further 70 test files that use the changed code ran before the merge in two halves, 723 and 607 passes, with a small overlap. The 13 database errors came from my own test settings and from two runs sharing one server; all 13 pass when run properly. The two full-app failures were a package missing from the shared venv and a time limit on a busy Mac; both pass alone. The transcription one is close to its 150 second limit here: it passed in 136 seconds, and timed out twice at a load of 60 to 77. A last wider run on the merged code is still to do, after PRs 6065 and 6070.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
