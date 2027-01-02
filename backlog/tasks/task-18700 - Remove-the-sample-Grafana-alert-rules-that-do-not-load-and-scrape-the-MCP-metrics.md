---
id: TASK-18700
title: Remove the sample Grafana alert rules that do not load and scrape the MCP metrics
status: Done
labels:
- monitoring
- docs
dependencies:
- TASK-18691
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Grafana refuses both files in Helper_Scripts/Samples/Grafana/alerts (rule group has no folder set). Most of their rules repeat the maintained ones in Docs/Deployment/Monitoring/Alerts or query metrics the app never records. The MCP metrics exist only on /api/v1/mcp/metrics/prometheus, which neither shipped Prometheus configuration scrapes, so the MCP alert rules never have data.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Helper_Scripts/Samples/Grafana/alerts is gone, its README points to the maintained rules, and its rules with a live metric and no maintained equivalent are in the maintained files
- [x] #2 Every rule left in the repository loads and evaluates in a real Grafana, fires on breaching data and stays quiet on healthy data
- [x] #3 Both Prometheus configurations scrape the MCP route with the same credential handling as their existing job and pass promtool check config
- [x] #4 Docs/Published/Monitoring is identical to its source
- [x] #5 test_worker_container_packaging.py and the monitoring docs tests pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Sample monitoring configuration; no new decision.
Sample rules: 3 of 8 moved (RAG cache hit ratio, LLM cost rate, MCP connection errors). Three repeat maintained rules (HTTP p95, HTTP 5xx, MCP p95). Two query metrics the app never records: llm_request_duration_seconds is only observed by the unused track_llm_usage decorator, and nothing calls StreamTracker.timeout(). The cache rule counts a missing hit series as 0, so a cache that never hits fires.
Grafana 13.4.1 with backfilled Prometheus servers: all 18 rules (16 in the four files, 2 in the README) load and evaluate. Breaching data: all fire. Healthy and empty data: none. Idle data: only tldw_rag_reranker_docs_low, as its text says. Cache misses without any hit: only the cache rule. Prometheus unreachable: every rule reports an error.
promtool check config (v3.8.1) passes for both files. It first failed on Docs/Operations/monitoring/alerts/embeddings_slos.yaml, which was not valid YAML; Prometheus of Dockerfiles/Monitoring exited with code 2 because of it. Fixed here, with a test.
Live: Prometheus scraped a running API with both configurations (the embeddings one in a copy with the login added to both jobs, as its comment says); both jobs up, mcp_request_duration_seconds arrives. The MCP route answers 401 without login and 403 to an address outside MCP_ALLOWED_IPS, whose default is loopback only. With that setting widened the API needs explicit MCP_JWT_SECRET and MCP_API_KEY_SALT to start. Checked with a forwarded address, not with the API in a container.
Left alone: the counters are per uvicorn worker, so rates are wrong with more than one (now said in Alerts/README.md); docker-compose.yml, single-user and host-storage pass no MCP_ALLOWED_IPS to the API, so it needs a Compose override; Docs/MCP/Unified/System_Admin_Guide.md still tells Prometheus to scrape localhost:9090/metrics for MCP.
One independent review: its points on login-free MCP routes, reverse proxies, worker counters and three CHANGELOG statements are fixed. Bandit: not run, no product Python changed.
Tests: 87 pass in test_worker_container_packaging.py, test_monitoring_docs_contract.py and test_production_probe_contract.py. tests/Docs and the Backlog format test: 215 pass, 3 fail in test_docs_published_refresh.py, the same three as on the base commit (older drift outside Monitoring, see TASK-18668).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The sample Grafana rules that did not load are deleted and the three useful ones are in the maintained files; all 18 rules evaluate in Grafana 13.4.1. Both Prometheus configurations scrape the MCP metrics, checked against a running API, and the Prometheus of Dockerfiles/Monitoring starts again. The API must allow the address of Prometheus in MCP_ALLOWED_IPS.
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
