---
id: TASK-15185
title: Eliminate per-request fixed costs in auth, ChaCha deps, MCP tools/list, config
  loading
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch 1. Plan: Docs/Plans/2026-10-06-perf-batch-1-request-fixed-costs-implementation-plan.md. PBKDF2 verify cache + to_thread (api_key_manager.py:526); ChaCha dep default-character ensure-once + TTL health + log demote (API_Deps/ChaCha_Notes_DB_Deps.py:802); MCP tools/list batched RBAC resolution (MCP_unified/protocol.py:2004); cache load_and_log_configs (core/config.py:3743).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-13513 to TASK-15185 on 2026-10-31 (TASK-13960): TASK-13513 now names only "Qualify live Knowledge retrieval answer quality citations and latency" (backlog/tasks/task-13513 - Qualify-live-Knowledge-retrieval-answer-quality-citations-and-latency.md). Before 2026-10-31 both tasks used TASK-13513; Docs/Development/Backlog_Task_Id_Renumbering.md lists every renumbered id.
Worktree codex/backend-perf-remediation-20261006. Commits: f91664282d (PBKDF2 positive-only verify cache, TTL 30s/256 entries, to_thread offload, secret-digest-bound cache key — plan amended after review caught bypass window in literal two-tuple key); f5e8de7057 (tools/list resolves RBAC permission context once per request: exactly 3 queries regardless of tool count, decision-order parity proven by 9x4 matrix, per-module checks ride same closure); e7276841cf + 283a8edaf9 (ChaCha dep: ensure-once per instance with soft-failure retry, 60s health-probe TTL with eviction preserved, INFO log demoted; config: load_and_log_configs cached snapshot with refresh invalidation, mutation audit recorded, no deepcopy needed). Tests: 7+41+9 new; no-Docker AuthNZ subset 2822 passed; Bandit 0 new findings across all touched paths. All four task reviews Approved; one fix round (soft-failure marker) scoped re-reviewed clean.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batch 1 landed: per-request fixed costs removed from auth (28.6ms PBKDF2 now once per 30s window per key), MCP tools/list (was up to 5 queries x 300 tools per call, now 3 total), ChaCha dependency (no per-request ensure task/probe/INFO log), and config loading (full dict rebuild cached). Reviews: 4 Approved, 1 fix round verified. Batches 2-7 can proceed.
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
