---
id: TASK-18720
title: Sum the Prometheus counters of all API workers on every scrape
status: Done
labels:
- monitoring
- metrics
dependencies:
- TASK-18700
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Each Uvicorn worker keeps its own Prometheus counters, and docker-compose.yml starts four. A scrape of /metrics, /api/v1/metrics/text or /api/v1/mcp/metrics/prometheus reaches any one worker, so a counter seems to jump back and forth and rate() reads each drop as a reset. Rates are wrong and alert rules can fire without a cause.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The fault is shown on a live API with several workers and a real Prometheus
- [x] #2 With several workers, sum(rate(...)) over a known request load matches the load on the API and the MCP metrics routes
- [x] #3 With one worker the output of all three routes is unchanged
- [x] #4 A scraped total never falls while the server runs, also when a worker dies or a snapshot cannot be written
- [x] #5 The note on workers in Docs/Deployment/Monitoring/Alerts/README.md and its published copy is updated
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes, ADR-375 (Proposed). Each worker publishes its metrics text to a shared private directory every 5 seconds; a scrape publishes its own worker's text and returns the sum of the counters and histograms in all published texts.
Live check: the API with 3 workers through run_server_guarded_mcp, Prometheus v3.8.1, scrape interval 6 s, constant load of 5.0 requests/s on an HTTP route and on MCP ping for 78 s. The scratch launcher only lengthened Uvicorn's worker health ping, because the overloaded machine missed the 5 s limit during startup.
- Before: sum(rate[1m]) 3.3 to 3.7 (HTTP) and 3.1 to 3.3 (MCP), raw values fell (54 to 30, 78 to 52). Idle for over a minute: 6.4 requests/s instead of 0.
- After: 4.8 to 5.2 (HTTP and MCP, repeated on the final code), no resets, idle 0. The histogram count gives the same.
- One worker killed with SIGKILL during the load: 4.7 to 5.0, no resets, no fall.
One worker: the bodies of the API and the MCP route are byte-identical to those of the base commit.
Independent review before these last refactorings: 7 findings, 6 fixed. Of the seventh (guides that start several workers another way), the Gunicorn example with --max-requests is left alone, because every replaced worker leaves a file; Alerts/README.md says so. An unlistable directory, a failed first write, a carriage return in a label and a half rendering each made a total fall or broke scrapes; each has a test that failed before the fix.
Not checked: the Docker image, Gunicorn, Windows, and the optional OpenTelemetry Prometheus reader (not installed locally).
Left as they are: gauges, the JSON metrics routes and POST /metrics/reset cover the answering worker only.
Tests on the final code: tests/Metrics and tests/Monitoring 282 passed; startup, shutdown and service container 85 passed; MCP transport and metrics 13 passed. Before the last refactoring also container packaging, path classifier, OpenAPI contracts (in 640 passed) and tests/Docs. Ruff and Bandit clean; mypy reports only three older RedisError lines in endpoints/metrics.py.
Older failures on the base branch that name no file of this change: three in tests/Docs/test_docs_published_refresh.py and several ratchets in tests/lint (delegated callers, surface, singletons, env reads, env docs, layering, function size, endpoint patches, DB imports). env_read_baseline.json gained one entry with its reason.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
With several API workers, /metrics, /api/v1/metrics/text and /api/v1/mcp/metrics/prometheus return the counters and histograms of all workers added up under unchanged names and labels, so rate() and the alert rules are right. The Docker launcher sets this up itself; other launchers need TLDW_METRICS_WORKER_DIR.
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
