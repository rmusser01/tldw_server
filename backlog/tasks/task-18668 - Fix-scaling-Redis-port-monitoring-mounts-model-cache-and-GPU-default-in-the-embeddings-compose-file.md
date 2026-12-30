---
id: TASK-18668
title: Fix scaling, Redis port, monitoring mounts, model cache and GPU default in
  the embeddings compose file
status: In Progress
labels:
- docker
- embeddings
dependencies:
- TASK-18653
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Five older faults in Dockerfiles/docker-compose.embeddings.yml, found by the review of TASK-18653. The documented --scale fails because each worker has a fixed container_name. The file publishes Redis on all interfaces without a password, also next to the multi-user file, which publishes none. Prometheus and Grafana mount paths that do not exist (../Config_Files/prometheus.yml, ../Samples/Grafana/provisioning). ../models is mounted at /app/Models while the app stores embedding models under /app/models. embedding-workers always reserves an NVIDIA GPU, so the stack does not start on a host without one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No worker service has a fixed container name, and Compose accepts the documented --scale command
- [ ] #2 The embeddings file publishes no Redis port of its own and no unauthenticated Redis UI beyond loopback
- [ ] #3 Every checkout path the embeddings file mounts exists, the Prometheus and Grafana ones included
- [ ] #4 Each worker that loads embedding models keeps them in the checkout's models directory
- [ ] #5 The stack has no GPU reservation unless docker-compose.embeddings-gpu.yml is added
- [ ] #6 docker compose config resolves with each of the four API files, with and without the GPU file
- [ ] #7 The compose header, READMEs, deployment guide with its published copy, and changelog describe the new behavior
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
