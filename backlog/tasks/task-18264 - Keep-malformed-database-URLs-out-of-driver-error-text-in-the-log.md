---
id: TASK-18264
title: Keep malformed database URLs out of driver error text in the log
status: Done
labels:
- security
- logging
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-up to TASK-18040. When a database or Redis password holds an unescaped special character, the driver takes part of it for the host name and quotes it in its error. Known places: the psycopg_pool warning 'error connecting in pool' for the pools in DB_Management/backends/postgresql_backend.py and RAG/rag_service/vector_stores/pgvector_adapter.py; the direct psycopg.connect in Jobs/manager.py when JOBS_PG_SKIP_SCHEMA_INIT is set; the rollback error in api/v1/endpoints/agent_client_protocol.py, which builds SandboxService; and the Redis factory's re-raised connection error without a fallback, which services/startup_resource_governor.py logs. Hiding all driver text would also hide useful detail such as 'connection refused', so prefer checking the URL first, as ensure_jobs_tables_pg does.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 None of the listed places logs any part of a made-up password that contains an unescaped @, / or a bad percent escape, except where the URL can be read both ways (first accepted limit in the notes)
- [x] #2 A refused connection or failed sign-in with a valid URL still logs its cause
- [x] #3 Every valid URL shape that connected before still connects, including several hosts and socket directories
- [x] #4 Tests with made-up passwords fail before the change and pass after it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This moves the Jobs URL check into one shared helper and calls it at the other connection points.

check_pg_conninfo() in core/security_utils.py parses the connection string with libpq's own parser and refuses it when the host, the port or the database name holds a leftover part of the password. It runs before the content database pool and direct connection, the pgvector adapter, JobManager._connect, negotiate_pg_dsn and PostgresStore connect. Errors about a valid URL keep their text. The Redis factory checks its URL the same way and keeps raising redis.ConnectionError.

The Jobs probe in negotiate_pg_dsn also sent the misread part to the DNS resolver before any check ran. The ACP rollback endpoint is unchanged: PostgresStore now refuses the URL, so every user of SandboxService is covered.

An Opus review found that any percent escape after the misread part defeated the first version of the database name check. The check now works on the raw URL, split the way libpq splits it. The same review led to refusing two more host shapes, accepting ports with spaces or a sign, and accepting unix://localhost/... for Redis.

A second pass found that normalize_pg_dsn split a Jobs URL at "#", which libpq does not do. That hid a misread password from the check, and it also replaced a valid password that contains "#" with a wrong one. Both are fixed.

A later review of the whole change found six more points, all handled:
- The Redis lock for database migrations (Infrastructure/distributed_lock.py) built its own client and chained the driver error, which the app logs when a user database needs a migration. It now runs the same check. A refused connection still names its cause.
- "user:12/three@host" is now refused: a URL with a port and an "@" in the database name, but no user, is a password cut at "/".
- JobManager._connect raises a RuntimeError. The admin endpoints answered a ValueError with "400 Bad Request", although the request was fine.
- normalize_pg_dsn keeps a "+" in the query, as libpq does. In "options" it still reads "+" as a space, because existing URLs can depend on that.
- DatabaseConfig.from_env no longer repeats the urlparse error, which can quote the whole password.
- For a "key=value" string the refusal now says to use single quotes; percent-encoding does not work there. DatabaseConfig quotes its separate settings itself since PR 6035, so this matters for the pgvector settings and hand-written strings.

After TASK-18040 was merged into this branch, another review of the merged code led to these changes:
- A URL that urlparse rejects, such as one with a full-width "?" in the password, is refused for DATABASE_URL, WORKFLOWS_SCHEDULER_DATABASE_URL, SYNC_V2_DATABASE_URL and the Jobs URL. The urlparse error quoted the password.
- The migration lock names a refused Redis URL in its own message and no longer chains that error.
- When the AuthNZ pool cannot start on PostgreSQL, the log says to check DATABASE_URL and to percent-encode the password. The pool itself uses asyncpg, which this check does not cover: it still looks up part of a misread password as a host name, but nothing of it is logged.

Tracebacks: PR 6035 turned off variable values in the server's console log sinks (app/main.py). As a second line of defence, the Redis factory, Jobs, the sandbox store and the migration lock drop the frames that hold a refused URL, and DatabaseConfig leaves the URL and the password out of its repr.

Accepted limits, where a URL reads the same either way:
- "user:one@two/three@host", without a port or a database name, is accepted, because a database can be named "three@host".
- "user:one@@host" is accepted, because "@host" can be an abstract socket. Only the "@" of the password is exposed.
- An unescaped "@" in a socket directory in the host part, an abstract socket after a comma, a database named "a@b:c" or "a@b/c", and an "@" in the database name after a port without a user are now refused. They work when percent-encoded or given in the query. Jobs URLs with neither a user nor a host part ("postgresql:///app?host=/tmp") still fail in schema setup; that is the separate Unix-socket task.
- For Redis, unix://:password@/dir@/redis.sock is refused; so is a directory that ends in "@localhost". Both work with "%40".
- Jobs schema setup still refuses an unescaped "?" in a password, which libpq allows. It never worked there, because normalize_pg_dsn splits the URL at the "?". The error says to percent-encode it.

Sync: reading the port of a misread SYNC_V2_DATABASE_URL raised an error that quoted the password, and refused a valid URL with several hosts. Such a URL now reaches the shared check. A live run then showed Notes answering 503 for a misread URL with no cause in the log, so the Notes gate runs the check itself and names the setting. Only that gate does: raised where the setting is read, the error would count as permanent, and chats saved meanwhile would never reach Sync. A value with credentials but no usable scheme is refused as well; it used to become a SQLite file name. Notes then answer 503, as they already did for an unsupported scheme, and the log now names the setting. Chats saved while such a value is set do not reach Sync later. The Notes enrollment command prints the refusal instead of a traceback.

Verification of the final code (51b4f1c80b5, with PR 6065's final commit 47db606ada2 merged in):
- Redaction tests: 442 passed. ruff and mypy ratchets (mypy also without Pydantic, as in CI), bandit and pre-commit: nothing new.
- The real server starts with valid URLs. In multi-user mode it refuses the misspelled `postgresq://` and exits with code 1. No file it wrote held any part of a password.
- Live Notes requests on e0048f0e826: 200 without a Sync URL; 503 with a quoted, a misread and a `mysql://` one, and the log names the setting.
- Suites on e0048f0e826 (redaction, Sync, Notes purge and admission, chat outbox, outbox drain, live configuration): 5,063 passed, 6 failed. 5 of them are among the 8 that fail on `dev`. The sixth, `test_signed_authority_pull_restores_clear_payload_and_retries_lookahead`, passed in four reruns. It depends on a 100 ms limit in the pull: delaying the second pull past that limit gives the same failure, and the Sync code and the test are the same as on `dev`.
- Opus reviewed the last Sync fix in three rounds; every finding is fixed.

Verification at 55835c5eebd, with PR 6035 and dev d9ac7b135ec merged in:
- Full suites (redaction, Jobs, sandbox stores, shared config keys, Infrastructure, vector stores, database, backup scope, AuthNZ database and pool units, Sync): 10817 passed, 8 failed. The same 8 fail on dev d9ac7b135ec.
- The real server was started 16 times, now also with two misread Sync URLs. No file it wrote held any part of a password.
- Static lint suite: 117 passed. ruff and mypy ratchets (mypy also without Pydantic, as in CI), bandit and pre-commit: nothing new.

Verification at 5a47e8d7ac8, before PR 6035 was merged in:
- 390 redaction tests pass; 144 of them fail on the TASK-18040 code (7b0db6f8b32) with a do-nothing stub for the new function.
- The real server was started 14 times against a private PostgreSQL 18 and Redis, with valid, misread and unreachable URLs. No file it wrote held any part of a password. A valid configuration starts normally.
- Full suites (Jobs, Utils, Services, Logging, sandbox stores, database, vector stores, Infrastructure, AuthNZ unit and SQLite, Sync): 16206 passed, 32 failed. 21 fail the same way on dev 5c90d7348f1. 9 depend on test order: test_research_chat_details.py leaves a user scope set, which breaks the same 9 tests on dev. 2 were in this change's own test file, whose log fixture saw nothing once app.main was imported; fixed and rerun.
- ruff and mypy ratchets, bandit and pre-commit: nothing new.
- Earlier, on the same private server: 23 combinations of connection path and valid URL connect (two hosts, "@" in a socket directory, raw and escaped passwords, key=value strings), and a wrong password still logs "password authentication failed".
- Opus reviews: every finding is fixed or listed as a limit above. The last pass found nothing.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A PostgreSQL or Redis URL whose password the driver would misread is now refused before connecting, so no part of it reaches a host lookup or the driver's error text. This covers the content database pool and direct connection, the pgvector adapter, Jobs, Sync, the sandbox store that the ACP rollback uses, and the Redis factory. Errors about valid URLs keep their cause. Jobs passwords that contain "#" now work.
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
