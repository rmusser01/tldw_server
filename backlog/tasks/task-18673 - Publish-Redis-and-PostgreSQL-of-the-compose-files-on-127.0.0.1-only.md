---
id: TASK-18673
title: Publish Redis and PostgreSQL of the compose files on 127.0.0.1 only
status: Done
labels:
- docker
- security
dependencies:
- TASK-18668
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Dockerfiles/docker-compose.yml and docker-compose.host-storage.yml publish Redis without a password on 6379 and PostgreSQL with the fallback password TestPassword123! on 5432, both on all interfaces. Anyone who reaches the host can read and write both. docker-compose.postgres.yml and docker-compose.pg.yml publish the same database port the same way and are documented or scripted as overlays on docker-compose.yml. Compose adds port lists up, so they must bind the same address, or port 5432 is published twice and the container cannot start.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 docker compose config shows Redis and PostgreSQL on 127.0.0.1 for docker-compose.yml and docker-compose.host-storage.yml
- [x] #2 docker-compose.postgres.yml and docker-compose.pg.yml, pgbouncer included, publish on 127.0.0.1, and each still combines with docker-compose.yml without publishing a port twice
- [x] #3 A test fails when a compose file publishes Redis or PostgreSQL beyond 127.0.0.1
- [x] #4 Docs and changelog state the new binding and what users who connect from another machine must do
- [x] #5 Compose files, scripts and docs that are left alone are listed with the reason
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Deployment defaults change; no new architectural decision.
Who relies on the old form: nobody in the repo. run-authnz-tests.sh, the local-app guides and the Jobs docs use localhost; the Makefile and CI workflows start none of these files; smoke_onboarding_commands.sh only runs config. README.md combines docker-compose.yml with docker-compose.pg.yml and the smoke script combines it with docker-compose.postgres.yml. With only the base file changed, compose config showed 5432 published twice for both pairs, so those two files changed too, PgBouncer (6432) included.
Compose files left alone because they publish neither service: single-user, multi-user-postgres, production, postgres-ci, override, embeddings, and the other overlays.
Left alone, same exposure but not compose files of this repo: docker run in Helper_Scripts/launch_postgres.sh and Helper_Scripts/Testing-related/start_postgres_for_tests.sh, and sample snippets in Docs/Deployment/Embeddings-Deployment-Guide.md, Docs/Deployment/horizontal-scaling.md (with their published copies), Docs/AuthNZ/AUTHNZ_DATABASE_CONFIG.md and Docs/Development/POSTGRES_SETUP_GUIDE.md. docker-compose.pg.yml keeps its fixed postgres/postgres passwords, and Redis has no password setting.
Independent review: no blocker; every finding fixed (fixed passwords of docker-compose.pg.yml, Redis advice, Docker Engine before 28.0.0, test gaps for other ports syntax, the override example that named localhost inside a container).
Tests: 72 in test_worker_container_packaging.py, 96 in test_docker_public_profile_compose.py (10 failed before the change), 87 in the other Docker, Makefile and audio sidecar files, 342 in the production files, 211 in tests/Docs. Three failures in test_docs_published_refresh.py come from 29 other published docs that are out of date; the guide changed here is not among them. Bandit on the changed test file: the same 65 low B101 (assert) results as before the change; no product Python changed. No container was started.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
docker-compose.yml, host-storage, postgres and pg publish PostgreSQL, Redis and PgBouncer on 127.0.0.1 only, and still combine without publishing a port twice. Dockerfiles/README.md has a Database ports section and the changelog says what users who connect from another machine must do: an SSH tunnel, or PostgreSQL on a private address with their own password. Checked with docker compose config, not in running containers.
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
