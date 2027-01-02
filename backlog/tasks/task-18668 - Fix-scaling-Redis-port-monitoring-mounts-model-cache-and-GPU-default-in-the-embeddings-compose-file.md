---
id: TASK-18668
title: Fix scaling, Redis port, monitoring mounts, model cache and GPU default in
  the embeddings compose file
status: Done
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
- [x] #1 No worker service has a fixed container name, and Compose accepts the documented --scale command
- [x] #2 The embeddings file publishes no Redis port of its own and no unauthenticated Redis UI beyond loopback
- [x] #3 Every checkout path the embeddings file mounts exists, the Prometheus and Grafana ones included
- [x] #4 Each worker that loads embedding models keeps them in the checkout's models directory
- [x] #5 The stack has no GPU reservation unless docker-compose.embeddings-gpu.yml is added
- [x] #6 docker compose config resolves with each of the four API files, with and without the GPU file
- [x] #7 The compose header, READMEs, deployment guide with its published copy, and changelog describe the new behavior
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Deployment configuration follows existing contracts; no new decision.
All five faults are real. Scaling: Compose's dry run refused the documented command because of the custom container name; it now creates all seven worker containers. Redis: Compose adds port lists up, so a loopback binding here would clash with the public one of docker-compose.yml; the port is dropped instead. No script or document needs it from the host with this file. Model cache: the content workers embed too and had no model mount at all; both now mount models/ at /app/models, and Dockerfile.worker creates that directory. GPU: docker-compose.embeddings-gpu.yml.
Found on the way, same faults: Grafana mounted ../Samples, which does not exist. Redis Commander (no login) and Grafana (admin/admin) could reach Redis from the network; every port this file publishes is now on 127.0.0.1. Prometheus could not reach the API on Linux; it now joins the API's network and scrapes app:8000. The metrics route answers 401 without a login (checked with a request), so the operator adds credentials in an untracked copy (TLDW_PROMETHEUS_CONFIG). Five queries in rag-slo-alerts.yml had no relativeTimeRange, which Grafana refuses at start according to its source; not run in Grafana.
Not verified: no container was started (Docker's disk is read-only). The checks are docker compose config for the four API files with and without the GPU file, the scale dry run, and the smoke script with a stand-in for docker run.
Left alone: docker-compose.yml and docker-compose.host-storage.yml publish Redis and PostgreSQL on all interfaces; two containers that export the same ONNX model for the first time can read each other's unfinished file, now that the store is shared; the math expressions in rag-slo-alerts.yml.
Bandit: not run, no product Python changed.
Two independent reviews; all findings fixed or listed under 'Left alone'. The second one confirmed from Grafana's source that the math expressions cannot stop it from starting. Tests: 72 in test_worker_container_packaging.py; 428 in the Docker, Makefile, sidecar and production files; 180 in tests/Docs. Three failures in test_docs_published_refresh.py are older drift of 25 other published docs.
Container check (2026-12-30, Docker Desktop on a Mac, multi-user stack at f0892708a66 with images built from it, own project, ports and volumes): replaces 'Not verified' above. The documented --scale command started all seven workers and each reads its queue; the six inspected run as the API's user, without restarts. An uploaded document got its embeddings (2 of 2) and the API read them. The model landed in models/ and three more jobs after recreating the embedding workers downloaded nothing. Grafana 13.4.1 started with its data source, dashboard and all 16 rules, none with an error. Prometheus answered 401 without credentials and scraped /metrics with them through TLDW_PROMETHEUS_CONFIG; the MCP target answered 403, as documented without MCP_ALLOWED_IPS. smoke_embedding_worker_image.sh passed. GPU file: Docker received the NVIDIA request and refused it for want of a driver, so no worker has run on a GPU. Also not checked: a native Linux host, and the 5432 and 6379 bindings of docker-compose.yml outside compose config.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The embeddings stack scales with the documented command, starts without a GPU (docker-compose.embeddings-gpu.yml adds one), publishes nothing beyond 127.0.0.1 of its own, keeps downloaded models in the checkout, and its monitoring services mount files that exist and reach the API. Compose resolves it with all four API files, and the multi-user stack ran in real containers; a real GPU and a native Linux host are untested.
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
