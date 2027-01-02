---
id: TASK-18705
title: Let the production API image write its models folder and docker-compose.yml's
  user databases volume
status: Done
labels:
- docker
- embeddings
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Dockerfile.prod runs the API as appuser (uid 10001) while /app belongs to root. The API cannot create /app/models, so local HuggingFace embedding models and FlashRank fail with PermissionError and vector search returns nothing. docker-compose.yml mounts chroma-data at /app/Databases/user_databases, a folder the image lacks, so Docker creates a fresh volume as root and the API cannot create user_databases/<id>. Create both folders in the image as appuser, keep downloaded models across container recreation, and document what owners of an existing root-owned volume must do.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The production image contains /app/models and /app/Databases/user_databases owned by appuser
- [x] #2 Downloaded models survive recreating the API container with docker-compose.yml, single-user, multi-user and host-storage files
- [x] #3 In real containers with fresh volumes docker-compose.yml's API stores an uploaded document and vector search with a local model returns it
- [x] #4 An upgrade with an existing root-owned chroma-data volume is checked and its owner steps documented, with no data moved to another volume
- [x] #5 Docs and CHANGELOG are updated
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The image and compose files gain a folder and a cache volume; no data path or storage rule changes.
Decision: downloaded models go to a new models-data volume at /app/models (docker-data/models with host-storage). The production file is unchanged. Parakeet, cross-encoder rerankers and KittenTTS use other caches and are still downloaded again; HF_HOME was not moved into /app/models, because on a Linux host-storage install with a root-owned docker-data/models it would break downloads that work today.
Upgrade: Docker gives an empty root-owned volume the image folder's owner when the container is recreated. A volume with files keeps its owner and needs the chown in Dockerfiles/README.md.
Checked in real containers on 2026-12-30 (Docker Desktop on a Mac, arm64): the old image did not start with docker-compose.yml on fresh volumes. With the new image: fresh install, upgrade of those same volumes, and a volume full of root-owned files repaired with the documented command (56 files, checksums unchanged) each return the uploaded document by vector search with all-MiniLM-L6-v2. Embeddings were made by a redis_worker run from the API image, not by docker-compose.embeddings.yml. The model file survived recreating the container. single-user, multi-user and host-storage: both folders writable on fresh storage. The new CI step fails on the old image and passes on the new one. Not checked: a Linux host.
PR #6116: its smoke_embedding_worker_image.sh stops on the API's models-data mount; whichever lands second must handle it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Dockerfile.prod creates /app/models and /app/Databases/user_databases for the API's user, and the compose files keep downloaded models in a volume. docker-compose.yml's API now starts on fresh volumes, stores documents and finds them by vector search with a local model.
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
