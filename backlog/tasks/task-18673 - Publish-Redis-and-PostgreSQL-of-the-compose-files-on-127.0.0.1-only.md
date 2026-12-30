---
id: TASK-18673
title: Publish Redis and PostgreSQL of the compose files on 127.0.0.1 only
status: In Progress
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
- [ ] #1 docker compose config shows Redis and PostgreSQL on 127.0.0.1 for docker-compose.yml and docker-compose.host-storage.yml
- [ ] #2 docker-compose.postgres.yml and docker-compose.pg.yml, pgbouncer included, publish on 127.0.0.1, and each still combines with docker-compose.yml without publishing a port twice
- [ ] #3 A test fails when a compose file publishes Redis or PostgreSQL beyond 127.0.0.1
- [ ] #4 Docs and changelog state the new binding and what users who connect from another machine must do
- [ ] #5 Compose files, scripts and docs that are left alone are listed with the reason
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
