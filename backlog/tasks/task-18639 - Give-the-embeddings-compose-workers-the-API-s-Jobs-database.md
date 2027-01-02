---
id: TASK-18639
title: Give the embeddings compose workers the API's Jobs database
status: Done
labels:
- docker
- embeddings
- jobs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Dockerfiles/docker-compose.embeddings.yml gives its chunking, embedding, storage and content workers no JOBS_DB_URL, so they open SQLite at /app/Databases/jobs.db. In multi-user mode the API entrypoint sets JOBS_DB_URL to PostgreSQL. The workers then never see the root jobs: they cannot update a job's status or notice a cancellation, which data-subject erasure of queued embeddings work (TASK-18620, ADR-374) relies on. The merged stack also leaves redis on tldw-network only while the API is on the default network, so the API cannot queue work for these workers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All four workers receive JOBS_DB_URL and join the default network that reaches postgres
- [x] #2 In the multi-user PostgreSQL stack a worker finds and updates the root job of a queued message
- [x] #3 A test fails when any of the four worker services lacks the setting or the network
- [x] #4 The embeddings deployment guide says that workers must share the API's Jobs database
- [x] #5 The API and the workers share a network with redis when the embeddings file is merged with docker-compose.multi-user-postgres.yml
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Deployment configuration follows the existing Jobs contract; no new decision. ADR-374 (TASK-18620, separate branch) already names a shared Jobs database as a condition.
Confirmed with 'docker compose config' on the merged files: no worker had JOBS_DB_URL, chunking and storage workers were not on the default network, and redis was on tldw-network only while the API is on default.
Live check (Docker could not start containers: its disk was read-only): the real API entrypoint in multi_user mode against a private PostgreSQL 18 and Redis, then the four real worker processes with the environment Compose resolves. Old file: 4 of 4 messages consumed, 4 of 4 root jobs still queued. New file: 20 of 20 root jobs found and updated.
JOBS_PG_SKIP_SCHEMA_INIT=true: without it, each JobManager in a worker repeats the Jobs DDL and PostgreSQL reported 'deadlock detected' against another worker's update in 2 of 2 runs; with it, none in 20 messages. An interrupted message is redelivered after EMBEDDINGS_REDIS_RECLAIM_IDLE_MS.
Not checked: the containers themselves (image build, container networking).
Independent review: findings on the cancellation wording, the TLDW_DATABASE_URL_OVERRIDE rule and the storage mounts are fixed in the texts. Criterion 2 narrowed to the multi-user file.
Known limits, left for follow-up: docker-compose.yml gives its API no REDIS_URL, so that API still does not reach redis; the workers' chroma-data volume hides user_databases of the multi-user API (the guide says to delete the line); docker-compose.host-storage.yml keeps its data in bind mounts; each JobManager on PostgreSQL still repeats the Jobs DDL in the API.
Tests: 27 passed in the four closest files; 34 files that read compose files or the guide: 735 passed, 7 failed. Four audio failures came from a temp folder outside the allowed base (6 passed with the default). Three in test_docs_published_refresh.py are existing drift of other published docs on dev; this guide's copy is in sync.
Bandit: not run, no product Python changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
All four embeddings workers get the API's JOBS_DB_URL, join the network that reaches postgres, and skip the Jobs schema step; redis joins the API's network. The guide and the compose header state the shared Jobs database requirement and how to set it in multi-user mode. A test covers all four services.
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
