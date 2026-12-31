---
id: TASK-18740
title: Make the PostgreSQL health checks wait for the server that accepts TCP
status: Done
labels:
- postgres
- docker
- ci
- docs
dependencies:
- TASK-18730
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On first start the postgres image runs a temporary server that listens only on its Unix socket and then restarts. The health checks of five compose files, eight CI service containers and two deployment guides run pg_isready on that socket, so services that wait for service_healthy can start while the database is about to shut down. The same fault was fixed for the helper scripts and the test fixture in TASK-18730.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No health check in the compose files, the workflows and the two guides answers for the temporary first-start server
- [x] #2 One test fails when a compose file, workflow or deployment guide runs pg_isready in a container over the socket
- [x] #3 The preflight accepts the shipped production compose file and existing copies of it, and a rollback to a released image still passes that image's own preflight
- [x] #4 A real container held in its first-start phase is not reported healthy
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR path: n/a. Reason: a fix to health checks that follows the readiness rule of TASK-18730.
Production file: the health check command stays as it is and the postgres service sets PGHOST=127.0.0.1, which pg_isready reads. With -h in the command, the preflights of v0.1.42 to v0.1.47 reject the file (topology_postgres_auth), and a rollback runs the older image's preflight on the current file, so it would stop after the data restore with the app down. The old command therefore stays the only accepted one, and existing copies of the file still pass.
Real containers (postgres:18-bookworm, own names, removed afterwards), held in the first-start phase by an init script: the old production check reported healthy; the checks of the production, base, pgvector, multi-user and host-storage files stayed at starting, and a TCP query worked as soon as each turned healthy. The CI service options and the guide samples were checked by the test only.
Independent review: no blocker; fixed the changelog advice on when to edit an existing copy, loopholes in the guard test, a note on custom images, and the sleep 5 in POSTGRES_SETUP_GUIDE.md.
Known limit: the path classifier starts no backend tests for a pull request into dev that changes only Compose files or guides, so the guard then runs only in later full runs. This was so before.
Tests: guard written first and seen failing on exactly the 12 faulty files; 1259 passed (CI contracts, shards, packaging), 713 passed and 3 failed (Docs, preflight, production deploy, compose), 385 passed on the final state. The 3 failures are the older ones of test_docs_published_refresh.py (other published pages differ from their sources), as recorded in TASK-18730. Ruff and Bandit clean. A real docker compose config render of the production file passes the current preflight.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The PostgreSQL health checks of the compose files, the CI service containers and two deployment guides ask 127.0.0.1, so they no longer answer for the image's temporary first-start server. The production file does it with PGHOST so that the preflight of every released image still accepts it on rollback. One test covers all these files.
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
