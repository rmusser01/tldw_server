---
id: TASK-18691
title: Make the provisioned Grafana alert rules evaluate
status: Done
labels:
- monitoring
- docs
dependencies:
- TASK-18668
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
None of the 13 Grafana rules in Docs/Deployment/Monitoring/Alerts can be evaluated. Their math steps name other steps without `$` or call a PromQL function, and their threshold steps have no input and no evaluator. Grafana starts, but every rule fails with an error and then fires for that reason, so no alert says anything about the app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each rule in the four files evaluates in a real Grafana, fires on data that breaks its description and stays quiet on healthy data
- [x] #2 The metrics the rules query exist in the app, and the README says which route has them
- [x] #3 Docs/Published/Monitoring/Alerts is identical to the source directory
- [x] #4 A test fails for a rule in the old format
- [x] #5 The packaging test file and the monitoring docs tests pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Sample alert configuration; no new decision.
Run in Grafana 13.4.1 with four Prometheus servers holding known data: breaching, healthy, idle (counters stand still) and empty (no series).
Before: all 13 rules had health "error", with "non existent function A" (math) or "no variable specified to reference" (threshold).
Further faults that appeared once the format was right: range queries ("looks like time series data, only reduced data can be alerted on"); the 5xx rule's condition was the ratio, not its threshold; the faithfulness threshold was "above 0.85", its text says below; clamp_min(rate, 1) hid bad ratios below one claim per second; the "docs low with traffic" product was also positive when both parts were negative; four rag rules and the MCP rate limit rule say "per minute" but compared a per-second rate (now 60 * rate); a NaN condition fires, so every rule ends in a threshold.
noDataState is OK because the app exports a counter only after its first event; otherwise every new server would raise "no data" alerts.
Metrics: a request to the app in process showed the HTTP, claims and docs-scored metrics on /metrics and the MCP ones only on /api/v1/mcp/metrics/prometheus. The other reranker counters, the phase budget and the MCP rate limit hits were traced in the code, not triggered.
After: with breaching data all 13 fire; with healthy and empty data none does; with idle data only tldw_rag_reranker_docs_low fires, which is what its text says.
execErrState is Error: Grafana's default for provisioned rules fires each rule under its own name when Prometheus cannot be reached.
The two docs-scored rules need one scored document since the app started. Counting a missing series as zero would raise a false alarm on every busy server that does not use the LLM reranker, which is not the default.
The two sample rules in the README had the same fault and named a condition step that did not exist; they load and evaluate now.
Left alone: the README's mcp_validator_missing sample does not fire on a single event, because rate() does not count the first value of a new series; Helper_Scripts/Samples/Grafana/alerts does not load ("rule group has no folder set"); the sample Prometheus configurations have no scrape job for the MCP route.
Bandit: not run, no product Python changed.
Tests: 74 in test_worker_container_packaging.py and test_monitoring_docs_contract.py pass; 211 in tests/Docs pass. Three failures in test_docs_published_refresh.py are the older drift TASK-18668 describes; the same three fail on fa73f959e1c. The new test reports all 13 old rules and none of the new ones.
One independent review: the missing execErrState was a real fault and is fixed; its other points are fixed or listed above.
Also seen: Grafana 13.4.1 stops with exit code 1 on the rag-slo file from before TASK-18668 (no time range), as that task concluded from the source.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
All 13 provisioned Grafana rules evaluate and match their descriptions, checked in Grafana 13.4.1 with breaching, healthy, idle and empty data and with Prometheus unreachable. Before, every one failed with an error. A test rejects the old format.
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
