---
id: TASK-18712
title: Pass MCP_ALLOWED_IPS to the API in the Compose files
status: Done
labels:
- monitoring
- docker
- docs
dependencies:
- TASK-18700
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The MCP routes accept only loopback clients by default, so a Prometheus container gets 403 from /api/v1/mcp/metrics/prometheus. docker-compose.yml, docker-compose.single-user.yml and docker-compose.host-storage.yml do not pass MCP_ALLOWED_IPS to the API, so an operator needs an override file. Docs/MCP/Unified/System_Admin_Guide.md scrapes localhost:9090/metrics, where nothing serves MCP metrics.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The three Compose files pass MCP_ALLOWED_IPS to the API; unset or empty it stays 127.0.0.1,::1, checked with docker compose config
- [x] #2 With the variable set, a Prometheus container on the Compose network scrapes the MCP route; without it the route answers 403 as before
- [x] #3 Prometheus can have a fixed address in the Compose files, or the docs say how to give it one
- [x] #4 The MCP metrics examples in System_Admin_Guide.md use the API route with a login
- [x] #5 test_worker_container_packaging.py passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Passes an existing setting through; no new decision.
The default is written with :- so that an empty value stays loopback only; an empty allowlist would let every client in.
Fixed address: documented as a small override file in Metrics_Cheatsheet.md. It needs a subnet for the whole Compose network, which can clash with other networks, so the shipped files do not set one.
System_Admin_Guide.md: nothing listens on MCP_METRICS_PORT, so the nginx, firewall, environment and URL examples for port 9090 were wrong as well and are corrected.
Live check (Compose 5.8.1, Prometheus 3.8.1, API image built from the parallel branch claude/api-image-writable-folders, docker-compose.single-user.yml plus docker-compose.embeddings.yml and the documented override). Variable unset: MCP target down with 403, loopback 200 with login and 401 without. Variable set to loopback plus 172.30.0.200: MCP target up with series; another container on the same network still gets 403. docker-compose.yml and docker-compose.host-storage.yml: checked with docker compose config only.
Not covered: the override for the production edge network was only checked by merging the files.
Independent review: one finding (Compose before 2.37 does not reliably recreate a changed network), fixed in the text.
Found, not changed: docker-compose.monitoring.yml used as its header says mounts files that do not exist; proposed as its own task.
Bandit: not run, only a test file changed in Python.
Tests: 84 pass in test_worker_container_packaging.py (9 new, failing before the change). 135 pass in the Docker quickstart, public profile, Makefile and production probe suites. tests/Docs and the Backlog format test: 214 pass, the same 3 fail in test_docs_published_refresh.py as in TASK-18700 (older drift outside Monitoring). The strict MkDocs build test ran into its 300 s limit on the loaded machine; run again alone with a longer limit.
That build test passes alone in 479 s.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The API of the three Compose files gets MCP_ALLOWED_IPS from the operator and stays loopback only when it is unset or empty. A Prometheus container with a documented fixed address scrapes the MCP metrics, checked live; other containers still get 403. The MCP admin guide scrapes the API route with a login instead of a port that does not exist.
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
