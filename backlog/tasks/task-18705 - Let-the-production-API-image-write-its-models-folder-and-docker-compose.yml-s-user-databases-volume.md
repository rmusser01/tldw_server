---
id: TASK-18705
title: Let the production API image write its models folder and docker-compose.yml's
  user databases volume
status: In Progress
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
- [ ] #1 The production image contains /app/models and /app/Databases/user_databases owned by appuser
- [ ] #2 Downloaded models survive recreating the API container with docker-compose.yml, single-user, multi-user and host-storage files
- [ ] #3 In real containers with fresh volumes docker-compose.yml's API stores an uploaded document and vector search with a local model returns it
- [ ] #4 An upgrade with an existing root-owned chroma-data volume is checked and its owner steps documented, with no data moved to another volume
- [ ] #5 Docs and CHANGELOG are updated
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
