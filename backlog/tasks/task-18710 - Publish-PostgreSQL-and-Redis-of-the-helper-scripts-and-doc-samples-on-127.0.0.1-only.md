---
id: TASK-18710
title: Publish PostgreSQL and Redis of the helper scripts and doc samples on 127.0.0.1
  only
status: Done
labels:
- docker
- security
- docs
dependencies:
- TASK-18673
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-18673 bound the databases of the compose files to 127.0.0.1. Helper_Scripts/launch_postgres.sh and Helper_Scripts/Testing-related/start_postgres_for_tests.sh still publish PostgreSQL with a password that is in the repository on every interface, and sample snippets in four guides (two of them with published copies) do the same with PostgreSQL or a Redis without a password.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both scripts publish PostgreSQL on 127.0.0.1 only, and a test fails if either stops doing so
- [x] #2 launch_postgres.sh warns when the container it reuses is still published beyond 127.0.0.1
- [x] #3 No listed snippet publishes 5432 or 6379 on all interfaces, and the guides say what to do when another machine must connect
- [x] #4 The published copies of the two deployment guides stay identical to their sources
- [x] #5 The changelog states the new binding and what users of an existing container must do
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Follows the binding chosen in TASK-18673; no new architectural decision.
Who uses the scripts: only Docs/Development/Local-CI.md, Docs/Development/Self-Hosted-Runners.md and a comment in Helper_Scripts/ci/run_local_ci.py mention start_postgres_for_tests.sh; nothing calls launch_postgres.sh. No Makefile, workflow or test runs either, and both print localhost URLs, so nothing connects from another machine.
horizontal-scaling.md: its compose sample runs on one host, so loopback is right there. A new section shows private addresses with own passwords for instances on other hosts. The guide also lacked JWT_SECRET_KEY, without which multi-user mode does not start; added.
Tests: 4 new (3 failed before the change), against a fake docker. tests/Docs 211 passed and 3 failed in test_docs_published_refresh.py (older drift; both guides are identical to their published copies). 100 passed in test_docker_public_profile_compose.py and test_backlog_task_format_ratchet.py. test_env_vars_docs_ratchet.py: 4 passed, 1 failed on names in app/ that this change does not touch. Ruff and Bandit clean on the new test. Independent review: no blocker, all findings on this change fixed.
Real Docker, own containers: the old script published on 0.0.0.0 and [::], both new ones on 127.0.0.1; the warning appeared for the old container; dump, removal, re-run and restore brought the data back. The multi-host sample was checked with docker compose config only.
Left alone, found on the way: tests/_plugins/postgres.py starts the shared test container with -p PORT:5432 on every interface; both scripts call the server ready while the image's temporary first-start server still runs, so a command right afterwards can fail; Resource_Governance/governor_factory.py logs REDIS_URL with its password, but the app does not call it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
launch_postgres.sh and start_postgres_for_tests.sh publish PostgreSQL on 127.0.0.1 only, and launch_postgres.sh warns when a container it reuses is still open to other machines. The samples in the four guides do the same, and point to private addresses with own passwords or an SSH tunnel for other machines.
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
