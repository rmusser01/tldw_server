---
id: TASK-18745
title: Keep the metrics API key available to Prometheus in the production monitoring stack
status: Done
labels:
- docker
- monitoring
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Dockerfiles/Monitoring/docker-compose.production.yml the one-shot metrics-credential-init service copies the metrics API key into a tmpfs volume and exits before Prometheus starts. Docker unmounts a local-driver tmpfs volume when the last container that uses it exits, so the key is gone when Prometheus mounts the volume and no scrape can log in. TASK-18724 fixed the same fault in the non-production overlay. The deployment guide describes startup, key rotation and rollback with a container that exits.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The fault is reproduced with the production monitoring file before the fix
- [x] #2 Prometheus can read the staged key after the first start, after its own restart and after a key rotation done as the guide says
- [x] #3 A bad key file stops the start with a clear message, and a failed rotation goes back to the old key
- [x] #4 The guide and its published copy describe the staging service as it works, and the packaging and production-docs tests pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. It repairs an existing Compose file the way TASK-18724 repaired the overlay.

Cause: Docker empties a tmpfs volume when the last container that uses it exits. Reproduced on the unfixed production file: the staging container exited 0, /run/secrets/tldw_metrics_api_key did not exist in the Prometheus container and both scrape jobs failed with "no such file or directory".

The staging script is now the same as in docker-compose.monitoring.yml. The guide's rotation used "run --rm", which would now wait forever. It stops Prometheus and the staging service, which empties the tmpfs, and starts them again: a stale key cannot make the staging service look healthy. Cleanup commands use --remove-orphans, because plain down leaves a container of an interrupted "run" behind, with the key still mounted.

Live check 2026-12-30 (Docker 29.10.1, Compose 5.8.1, Prometheus v3.8.1, a local amd64 API image for staging): the start block and the rotation block were taken from the guide and run. The API was a stand-in that checks Bearer keys and offers the admin key routes; Alertmanager and Grafana were stand-ins too. Both scrape jobs were up after the start, after a restart of Prometheus, after a restart of the staging service and after a rotation, which revoked only the old key. A rotation whose key was refused (17000 bytes) went back to the old key and revoked the new one. A 0644 key file and an empty one stopped the start within 3 seconds, and the log said why.

Docker Desktop for Mac sometimes showed the container mode 0600 for a file just changed to 0644, and the staging script then accepted it. A plain container and a freshly written file showed 0644. Not seen on, and not tested on, native Linux.

Tests: the production-docs, packaging, Compose, Makefile and CI contract suites pass, except three tests in test_docs_published_refresh.py: other documents already differ from their published copies. An independent review found three minor points, all fixed. Bandit: no application code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
With the production monitoring file Prometheus can read the metrics API key after start, after its own restart and after a key rotation. A key file that is not accepted stops the start and the log says why. The deployment guide and its published copy describe the staging service as it works.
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
