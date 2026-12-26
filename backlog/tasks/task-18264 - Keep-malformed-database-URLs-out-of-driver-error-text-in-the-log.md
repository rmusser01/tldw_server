---
id: TASK-18264
title: Keep malformed database URLs out of driver error text in the log
status: In Progress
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
- [ ] #1 None of the listed places logs any part of a made-up password that contains an unescaped @, / or a bad percent escape
- [ ] #2 A refused connection or failed sign-in with a valid URL still logs its cause
- [ ] #3 Every valid URL shape that connected before still connects, including several hosts and socket directories
- [ ] #4 Tests with made-up passwords fail before the change and pass after it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This moves the Jobs URL check into one shared helper and calls it at the other connection points.

check_pg_conninfo() in core/security_utils.py parses the connection string with libpq's own parser and refuses it when the host, the port or the database name holds a leftover part of the password. It runs before the content database pool and direct connection, the pgvector adapter, JobManager._connect, negotiate_pg_dsn and PostgresStore connect. Errors about a valid URL keep their text. The Redis factory checks its URL the same way and keeps raising redis.ConnectionError.

The Jobs probe in negotiate_pg_dsn also sent the misread part to the DNS resolver before any check ran. The ACP rollback endpoint is unchanged: PostgresStore now refuses the URL, so every user of SandboxService is covered.

An Opus review found that any percent escape after the misread part defeated the first version of the database name check. The check now works on the raw URL, split the way libpq splits it. The same review led to refusing two more host shapes, accepting ports with spaces or a sign, and accepting unix://localhost/... for Redis.

A second pass found that normalize_pg_dsn split a Jobs URL at "#", which libpq does not do. That hid a misread password from the check, and it also replaced a valid password that contains "#" with a wrong one. Both are fixed.

Accepted limits, where a URL reads the same either way:
- "user:one@two/three@host" and "user:12/three@host", without a port or a database name, are accepted, because a database can be named "three@host".
- An unescaped "@" in a socket directory in the host part, an abstract socket after a comma, and a database named "a@b:c" or "a@b/c" are now refused. They work when percent-encoded or given in the query. Jobs URLs with neither a user nor a host part ("postgresql:///app?host=/tmp") still fail in schema setup; that is the separate Unix-socket task.
- For Redis, unix://:password@/dir@/redis.sock is refused; so is a directory that ends in "@localhost". Both work with "%40".
- Jobs schema setup still refuses an unescaped "?" in a password, which libpq allows. It never worked there, because normalize_pg_dsn splits the URL at the "?". The error says to percent-encode it.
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
