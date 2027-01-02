---
id: TASK-18653
title: Run the embeddings workers on the API's Redis, storage and settings under each
  API compose file
status: Done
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
- [x] #1 With each of the three API files the merged config gives the API and all four workers the same Redis and the same user storage
- [x] #2 All four workers resolve the API's AUTH_MODE, AuthNZ database, Jobs database and key without exported settings, and a test checks this for each API file
- [x] #3 The worker image smoke script uses the merged config
- [x] #4 The compose header and the deployment guide have no manual storage or Jobs steps, and the published guide is identical
- [x] #5 One embeddings job for a real media item completes in the multi-user stack
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Deployment configuration follows existing contracts; no new decision.
Confirmed with 'docker compose config' on the merged files: docker-compose.yml gave its API no REDIS_URL; the workers' chroma-data volume hid user_databases in the multi-user stack; the host-storage workers mounted named volumes instead of ../docker-data.
Design: volumes_from gives each worker the API's own mounts, so no per-file rules and no moved data. entrypoints/embeddings-worker.sh runs the API's own start script on a private copy of its env file. The API's script now records its auth mode in /app/Databases/.auth_mode at each server start and exports AUTH_MODE.
The chunking and storage workers do need AUTH_MODE: _get_user_id gives a job without an owner to the fixed single user unless the mode is multi_user.
REDIS_URL is set on the API in the embeddings file only, so docker-compose.yml alone is unchanged. With the overlay its API also uses Redis for the session cache, token revocation cache and MFA state. Rate limits stay in memory (RG_BACKEND).
Live check without containers (Docker's disk is read-only): real API entrypoint and launcher in multi_user mode, private PostgreSQL 18 and Redis, four real workers with the environment Compose resolves (hosts, ports and data paths replaced). A document uploaded through the API got its embeddings with all-MiniLM-L6-v2: job completed, 2 chunks, 2 embeddings, visible to the API.
Independent review: findings on mode switches, the default env file, the rate-limit text, the encryption key, slow API starts, stray .env paths, old images, test gaps and leftover key copies are fixed.
Container check (2026-12-30, Docker Desktop on a Mac, multi-user stack on fresh volumes, no GPU reservation, own ports and names): the job for an uploaded document completed, 2 embeddings, readable by the API; no file under /app/Databases belonged to another user. No run on a native Linux host.
Root-owned files: with the earlier worker script the same job also reported completed, but the API answered 500 for that user's vectors (root's 0600 .chroma-1.lock). embeddings-worker.sh now continues as the owner of .auth_mode through setpriv and keeps only CAP_DAC_OVERRIDE, because the mounted checkout and models/ belong to the host's user. The guide has a one-time chown for older files; it was tested on the volume the earlier script left.
On Docker Desktop bind mounts (docker-compose.host-storage.yml) root sees the files as its own, so the worker stays root there; the API could still open a 0600 file it made.
Second independent review: three low findings (the guide's symptoms, uid and gid not told apart in the test, this note), all fixed.
Found in the API's own container, not fixed here: Dockerfile.prod gives the API no writable /app/models, so it cannot embed a query with a local model; a fresh chroma-data volume of docker-compose.yml belongs to root, so the API cannot create user folders in it.
Older problems left alone: --scale fails because of container_name; Redis is published on all interfaces without a password; ../Config_Files/prometheus.yml does not exist; ../models is mounted at /app/Models while the app uses /app/models; the GPU reservation (now in the guide).
Tests: 60 in test_worker_container_packaging.py (58 before the user switch); wider groups of files that read compose files, entrypoints, READMEs or the guide: 204 + 441 + 64 passed. Three failures in test_docs_published_refresh.py are existing drift of other published docs. After the user switch: 60 passed there, and 913 passed, 1 skipped in the 24 CI and Utils test files that read these files. The smoke script passes with real containers in about 40 s, and its ownership check fails with the earlier worker script.
Bandit: not run, no product Python changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
docker-compose.embeddings.yml now works after any of the four API compose files without exported settings. The workers take the API's mounts, Redis, auth mode, databases and keys, and run as the API's user. An embeddings job completed in the multi-user stack in real containers.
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
