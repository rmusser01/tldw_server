---
id: TASK-18040
title: Keep database and Redis passwords out of the scheduler migration command and
  other log lines
status: Done
labels:
- security
- logging
- scheduler
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The scheduler migration command logs the full SchedulerConfig.database_url, password included. Other log lines and one error message do the same with database and Redis URLs, and the existing URL maskers return the password for some URL shapes (a raw @, : or / in the password, or a password given as a query parameter). Follow-up to PR 6035, which fixes the scheduler startup line and the log sinks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 migrate up and migrate down write no part of the database password to the log
- [x] #2 The scheduler, AuthNZ and Redis URL maskers hide passwords that contain special characters or are given as a query parameter
- [x] #3 No log, print or raise found in tldw_Server_API/app writes a full database or Redis URL with its password
- [x] #4 Tests with made-up passwords fail before the change and pass after it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This is a local fix with one small helper, not a durable architecture decision.

Merged dev on 2026-12-26 after PR 5003 (TASK-15721.1020) landed its own fix for part of this. dev's versions of Scheduler/config.py, Scheduler/backends/factory.py, AuthNZ/initialize.py and endpoints/auth.py are kept unchanged: they log only the backend type. The migration command now logs that label too. PR 5003 also removed the driver error text from the scheduler's PostgreSQL connection failure, so this change no longer has to land after PR 6035.

A second Opus review, of the merged code, found that the new Jobs URL check refused valid URLs with several hosts and no port, or with "@" in a socket directory. That is fixed. Also fixed: the AuthNZ SQLite config line for a mysql:// URL, the session manager error, the sandbox and embeddings A/B startup warnings, driver text next to a masked Redis URL, and URLs with options after a wrong separator.

A third Opus review, before queueing, found that the earlier notes claimed too much: a mysql:// DATABASE_URL was masked in db_config.py but still logged in full by UserDatabase_v2.py and backends/factory.py, and a DATABASE_URL in quotes or in "key=value" form was taken for a SQLite path and logged by several AuthNZ files. Fixed:
- UserDatabase_v2.py, backends/factory.py and db_config.py mask a SQLite path that is really a connection string (redact_sqlite_path).
- AuthNZ settings and the workflow scheduler now refuse a connection string with credentials but no usable scheme (in quotes, "key=value", or the scheme left out or mistyped), and multi-user mode refuses a DATABASE_URL that is neither PostgreSQL nor SQLite. Before, the app started on a SQLite file whose path contained the password. Single-user mode still ignores other databases' URLs, and UserDatabase now uses the same SQLite file as the connection pool there; before, it created a second one named after the URL.
- The refusal says so, without the URL, when an earlier start left the accounts in such a SQLite file, and the changelog says how to keep them. The second file that single-user mode created held only the default roles and short-lived Audio Studio tickets.
- The live check found two more places, both fixed. The AuthNZ SQLite startup check logged a valid PostgreSQL URL as a path, into system_logs.jsonl, on every start with accounts in PostgreSQL. A refused start logged a traceback whose variable values held the URL and the JWT secret; get_settings() now raises the same error without those frames.
- redact_connection_url hides a misplaced password that contains "@" and digits too long for a port, and keeps file: and upper-case SQLite paths readable.
- The migration lock error and the session manager's unknown-option error no longer quote the Redis client.
- The embeddings A/B warning now has a test.

Accepted limit: a mistyped URL whose password sits where the host or a plain path belongs (redis://FAKEpw:6379, redis://FAKEpw, redis://app:123/FAKEpw) cannot be told from a valid one.

Left for TASK-18264: driver error text that quotes part of a malformed URL in the PostgreSQL connection pools, the direct psycopg.connect in Jobs/manager.py, the ACP rollback error, and the Redis factory's re-raised connection error without a fallback. All were like this before.

Verification before the merge: new tests 113 passed; before the fixes 60 of the first 83 failed, then 12 and 2 of those added for review findings. Real migrate up/down with five made-up URLs: 1-2 leaking lines each before, none after. Jobs on PostgreSQL 191 passed; static lint suite 117 passed; ruff and mypy ratchets and bandit: nothing new. Failures seen in related suites also occur on the base commit.

Verification after the merge: 115 redaction tests and dev's 14 connection diagnostics tests pass; 38 of the checks added for the second review failed first. Real migrate up/down with five made-up passwords: ten runs, no leaking line. Jobs on PostgreSQL 194 passed. Static lint suite 117 passed; ruff and mypy ratchets and bandit: nothing new. Scheduler, Infrastructure, Resource Governance, AuthNZ and startup suites: 20 failures; 18 fail the same way on dev, one passes on both once tldw_profile_core is on the path, which that run lacked, and one expected the old sandbox wording and is updated.

Verification after the last reviews and the live check: 212 redaction and startup check tests pass; the new ones failed first. Real server with five DATABASE_URLs and the real migrate command with five passwords: no password or key in any file they wrote (three files before the last fixes). Jobs on PostgreSQL 194 passed. The remaining test failures also occur on dev. Static lint suite 117 passed; ruff and mypy ratchets and bandit report nothing new. Opus found nothing in the last round.

Merged dev twice on 2026-12-27, first after PR 6035 landed (23e8606b746), then d9ac7b135ec. Only CHANGELOG.md conflicted; both sides are kept. PR 6035 stops the server's log sinks from showing variable values in tracebacks. Opus reviewed both merges. Fixed after those reviews:
- AuthNZ initialize now says which setting stops the account setup.
- Multi-user mode compared only the start of the scheme, so postgresq:// and sqlite3:// were accepted, and one letter before "://" was taken for a Windows drive. All are refused now.
- The refusal no longer says that a file named after a sqlite3:// or postgresq:// URL holds the accounts. The pool used the path after sqlite3://, and did not open postgresq://. The changelog says so.
- C://data/users.db still counts as a Windows path.

Verification after those merges: real servers refused a quoted PostgreSQL URL and multi-user mysql://, postgresq:// and sqlite3://, and started with PostgreSQL and with single-user mysql://. The migrate command ran up and down with five passwords. No file held a password. Accounts and startup tests on a real PostgreSQL: 2003 passed, 13 skipped, 4 failed in test_startup_openapi.py, which fail the same way on dev. Scheduler, Redis, Jobs and embeddings A/B tests: 1901 passed, 605 skipped, 1 failed because the installed transformers lacks PreTrainedTokenizerFast. Password, log sink and settings tests on 42e28da821a: 652 passed; 6 cases of a new test failed because the traceback quoted the test itself, and pass after correcting that test. Static lint suite 117 passed; ruff and mypy ratchets: nothing new.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The scheduler migration command, the resource governor, the Redis factory's warnings, the AuthNZ database config, settings, session manager and token blacklist, Workflows, Jobs setup, the user database and SQLite backend setup, the migration lock, the startup check and the sandbox and embeddings A/B startup warnings no longer write database or Redis passwords. Lines that still show a URL mask it with redact_connection_url() in core/security_utils.py; the scheduler and AuthNZ setup use dev's database_url_backend_label(). A DATABASE_URL that would be mistaken for a SQLite file name is refused at startup. TASK-18264 covers the driver error text that is left.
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
