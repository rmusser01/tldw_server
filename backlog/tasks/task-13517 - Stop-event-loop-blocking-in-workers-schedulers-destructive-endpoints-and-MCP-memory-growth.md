---
id: TASK-13517
title: Stop event-loop blocking in workers, schedulers, destructive endpoints, and
  MCP memory growth
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch 5. Plan: Docs/Plans/2026-10-06-perf-batch-5-event-loop-workers-implementation-plan.md. Worker acquire tick via to_thread + single connection + drop duplicate reconcile (Jobs/manager.py:6159); SLO gauges from histograms at lower cadence (jobs_metrics_service.py:271); workflow pause backoff/event (Workflows/engine.py:515); diff-based scheduler rescans + shared user enumeration; bulk delete_chat_session; chunked empty-trash; export and attachment sync I/O off loop; watchlist alert-rules connection reuse; MCP metrics label whitelist + summary from counters; JWT manager token pruning.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Stage 1 complete (f24a5cd+f913689): acquire tick shares one connection across flags/reconcile/quota/recover (empty tick 5->2 conns, 1.6ms); duplicate reconcile gated on recovery count; all six workers off-loop via asyncio.to_thread; backoff doubling with max() cap + JOBS_EMPTY_POLL_MAX_SLEEP_SEC knob. Jobs suite 1321 passed. Stages 2-7 pending.
Stages 2-3 complete (ba29722+1f80179+ad2159a): SLO gauges SQL-aggregated (aliased columns; PG dict-row crash caught+fixed in review) at 60s cadence; workflow pause backoff 1->5s with seconds-based TTL/5 heartbeats (defective round-1 fix caught by re-review). Stages 4-7 pending.
Stages 4-5 complete (3ebf1c1+3787fdd, c94a945+99ded94): shared cached user enumeration (7->1 iterdir per cycle) + workflows rescan signature-diffing (stale-signature hole caught+fixed); bulk conversation soft-delete (1 UPDATE via to_thread, was 1000x100 loop) + chunked trash purge off-loop. S6-S7 pending.
Stage 6 complete (a80f700+897236c+fc7d4e8): prompts/keyword export reads via run_in_threadpool; attachment write to_thread; alert-rules shared connections with per-path serialization (interleaving caught in review; reuse+concurrency tests). Export generation descoped (temp-file exporters). S7 pending.
All 7 stages complete: S1 acquire tick one-connection (5->2 conns; off-loop workers; backoff max() fix caught in review); S2 SQL-aggregated SLO gauges 60s (PG dict-row crash caught); S3 pause backoff + seconds-based heartbeats (defective round-1 fix caught by re-review loop simulation); S4 shared cached user enumeration + workflows signature diffing (stale-signature hole caught); S5 bulk conversation soft-delete (1 UPDATE) + chunked trash purge; S6 export/attachment off-loop + alert-rules shared serialized connections (interleave caught); S7 metric-key sanitization (digit collapse) + JWT expiry pruning (verified safe). Bench: jobs empty tick 5->2 conns. Reviews: 7 Approved, 6 fix rounds all re-reviewed clean. Bandit 0 throughout.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batch 5 landed: the event loop is free of continuous sync-SQLite polling (workers off-loop, one connection per tick, bounded backoff), schedulers diff instead of re-registering, destructive endpoints are bulk + off-loop, exports/attachments/alert-rules stop blocking, and the MCP memory growth (metric keys, token stores) is bounded. 6 review-caught bugs never shipped.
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
