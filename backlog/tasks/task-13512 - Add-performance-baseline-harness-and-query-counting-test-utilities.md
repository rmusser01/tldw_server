---
id: TASK-13512
title: Add performance baseline harness and query-counting test utilities
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch 0. Plan: Docs/Plans/2026-10-06-perf-batch-0-baseline-harness-implementation-plan.md. Create sqlite trace-callback query-counting test helper plus perf benchmark scripts for hot paths (API-key verify, RAG search reranker, chat request with history, jobs acquire tick); record baselines in Docs/Reviews/PERF_BASELINE_2026_10.md. Gates measurable verification for Batches 1-7.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented in worktree codex/backend-perf-remediation-20261006. Commits 7096dfa7aa (query-counting helper: count_statements/count_connections + tests, 5 passed) and 80d397868c (4 benchmark scripts + _fixtures + smoke test + Docs/Reviews/PERF_BASELINE_2026_10.md, 9 passed, bandit clean). Baselines: api_key verify 28.6ms/call; chat history 602 statements per 100-message load (100 DDL); jobs empty-tick 5 connections/1.93ms; reranker flashrank cold 43ms/warm 0.17ms (Batch 7 to add rerank()-call bench).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batch 0 landed: sqlite query-counting test helper + 4 offline hot-path benchmarks + recorded baselines in Docs/Reviews/PERF_BASELINE_2026_10.md. Both task reviews Approved (spec compliant, no Critical/Important findings; minors deferred to program ledger). Gates Batches 1-7 verification.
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
