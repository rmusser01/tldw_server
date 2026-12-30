---
id: TASK-18653
title: Run the embeddings workers on the API's Redis, storage and settings under each
  API compose file
status: In Progress
labels:
- docker
- embeddings
dependencies:
- TASK-18639
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Dockerfiles/docker-compose.embeddings.yml needs hand edits next to two of the three API files. docker-compose.yml gives its API no REDIS_URL, so it cannot queue embeddings work. docker-compose.multi-user-postgres.yml keeps user_databases inside app-data, and the workers' chroma-data volume hides it. docker-compose.host-storage.yml uses ../docker-data bind mounts, so the workers' named volumes are not the API's storage. In multi-user mode the operator must also export AUTH_MODE, JWT_SECRET_KEY, DATABASE_URL and JOBS_DB_URL for the workers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With each of the three API files the merged config gives the API and all four workers the same Redis and the same user storage
- [ ] #2 All four workers resolve the API's AUTH_MODE, AuthNZ database, Jobs database and key without exported settings, and a test checks this for each API file
- [ ] #3 The worker image smoke script uses the merged config
- [ ] #4 The compose header and the deployment guide have no manual storage or Jobs steps, and the published guide is identical
- [ ] #5 One embeddings job for a real media item completes in the multi-user stack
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
