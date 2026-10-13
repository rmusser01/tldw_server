---
id: TASK-13517
title: Stop event-loop blocking in workers, schedulers, destructive endpoints, and
  MCP memory growth
status: To Do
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
