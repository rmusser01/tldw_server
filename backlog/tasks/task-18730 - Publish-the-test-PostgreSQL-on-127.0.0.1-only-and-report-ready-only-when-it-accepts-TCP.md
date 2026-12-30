---
id: TASK-18730
title: Publish the test PostgreSQL on 127.0.0.1 only and report ready only when it
  accepts TCP
status: Done
labels:
- security
- tests
- postgres
- scripts
dependencies:
- TASK-18710
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared PostgreSQL fixture publishes its container, whose password is in the repository, on every interface. Its readiness check only opens the port, which Docker's proxy accepts before PostgreSQL listens. launch_postgres.sh and start_postgres_for_tests.sh call the server ready while the image's temporary first-start server (socket only) still runs, and the second prints ready even when its wait runs out.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The fixture publishes on loopback addresses only, and localhost, 127.0.0.1 and ::1 connect to a container it creates
- [x] #2 Both scripts report ready only after the server accepts TCP connections
- [x] #3 start_postgres_for_tests.sh fails with an error instead of printing ready when the server does not come up
- [x] #4 The fixture waits until PostgreSQL itself answers, not only until the published port opens
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR path: n/a. Reason: small fixes to test tooling that follow the loopback rule of TASK-18673 and TASK-18710.
Tests: written first and seen failing. 151 passed (scripts, fixture startup, path classifier, task format, DSN helper, AuthNZ fixture host). With fixture-created containers of their own: 12 passed (DB_Management) and 6 passed (AuthNZ) on both IPv4 and [::1] DSNs, and 11 passed on 127.0.0.1 with two AuthNZ_Postgres files. Ruff adds nothing new, Bandit clean, shellcheck not installed.
Real Docker, own containers: Docker's open port was accepted at 0.0 s, PostgreSQL answered after about 3.5 s. With an init script holding the temporary server open, pg_isready succeeded on the socket and failed with -h 127.0.0.1. After each script returned, a query worked at once.
Older failures, same names as recorded in TASK-18710: 3 in test_docs_published_refresh.py and 1 in test_env_vars_docs_ratchet.py. Independent review: no blocker, all five findings fixed (recreate advice, IPv6 DSNs, alternate-port fallback, caller test, wrong container name in Env_Vars.md).
Known limits: an existing container keeps its address, so the shared tldw_postgres_test stays open to other machines until it is removed; a container created for 127.0.0.1 does not answer on ::1. The health checks of the compose files, the CI service containers and two deployment guides still use pg_isready without -h.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The PostgreSQL test fixture publishes new containers on loopback only (and on ::1 when that is the configured host) and waits until PostgreSQL itself answers. launch_postgres.sh and start_postgres_for_tests.sh report ready only when the real server accepts TCP, and both fail with an error when it does not. Test DSNs bracket IPv6 hosts.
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
