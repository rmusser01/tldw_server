---
id: TASK-18724
title: Make the monitoring Compose overlay start with its shipped configuration
status: Done
labels:
- docker
- monitoring
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The header of Dockerfiles/Monitoring/docker-compose.monitoring.yml recommends starting it on top of Dockerfiles/docker-compose.yml. Compose resolves relative paths from the folder of the first file, so the bind mounts point at Dockerfiles/prometheus.yml, Dockerfiles/grafana/provisioning and a Docs folder above the repository. None exist. Started alone, as Docs/Operations/monitoring/README.md and make monitoring-up do, the paths resolve but there is no app service to scrape.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the documented command every bind source inside the repository exists, checked by a test that runs docker compose config
- [x] #2 With the documented command Prometheus loads the shipped configuration and rules and scrapes the API, and Grafana loads its provisioning files
- [x] #3 make monitoring-up joins the network of the running API stack, and make monitoring-down leaves that stack running
- [x] #4 The overlay header, the monitoring README and the other instructions name the same command and scrape address
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. It repairs an existing Compose overlay and changes no architecture.

Causes: (1) the mounts were written relative to Dockerfiles/Monitoring, but Compose resolves them from the folder of the first file, Dockerfiles; (2) Docker empties a tmpfs volume when the last container that uses it exits, so the API key staged by the one-shot init container was gone before Prometheus started.

Live check 2026-12-30 (Compose 5.8.1, Prometheus v3.8.1, Grafana 11.5.2, Alertmanager v0.30.1, a local amd64 API image of 2026-12-24): with the documented command Prometheus loaded 39 rules, found Alertmanager and scraped the tldw_server job; Grafana had the Prometheus data source and the three dashboards. The tldw_mcp job answers 403 until MCP_ALLOWED_IPS is set, as documented (TASK-18712). make monitoring-up joined the running stack without touching the API container, and make monitoring-down left it and its network, also with the API stopped. The key stayed readable after a restart of Prometheus and of the staging container. A key file with mode 0644 stops the start within 4 seconds, and the log says why.
For the live check the database ports were not published (both in use) and the owner of the new chroma-data volume was corrected by hand: without TASK-18705 (PR 6123) the API of docker-compose.yml exits on a fresh volume.

Tests: 702 passed (packaging, Compose, Makefile and docs suites). test_env_vars_docs_ratchet.py fails with the same five names on the base commit. An independent review found one important and seven minor points; the reported hang did not reproduce, the others are fixed.

Not changed: docker-compose.production.yml stages the key the same way (separate follow-up). The monitoring README still says the overlay mounts Dockerfiles/Monitoring/secrets for the SMTP password; it does not.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The monitoring overlay starts with the command in its header: its mounts resolve from Dockerfiles/, the service that stages the API key keeps running so Prometheus can read it, and Prometheus scrapes the API. make monitoring-up joins the project of a running API stack. A test renders both commands with docker compose config and checks that every bind source exists. The header, README, Makefile and related documents agree.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
