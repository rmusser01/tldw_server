---
id: TASK-17864
title: Fix PromptsDatabase worker-thread FD leak and Prompts_DB_Deps head-of-line
  close blocking (#5254)
status: Done
labels:
- bug
- prompts
- database
- critical
- retro-review
- backend
references:
- tldw_Server_API/app/core/DB_Management/Prompts_DB.py
- tldw_Server_API/app/api/v1/API_Deps/Prompts_DB_Deps.py
- tldw_Server_API/tests/Prompt_Management_NEW/unit/test_prompts_db_deps_lifecycle.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate the 2 Critical and 3 Important regressions found in retroactive code review of PR #5254: release retired worker-thread SQLite handles via weakref.finalize on thread-local guards instead of pinning strong references indefinitely in _open_connections, decouple evicted PromptsDatabase reader waiting from the FIFO close worker to prevent head-of-line blocking behind long-lived requests, make _get_thread_connection publication atomic under _connections_lock, prevent sync-close/in-flight-init/shutdown races, and handle concurrent close_all_cached_prompts_db_instances cleanly. ADR required: no — targeted resource-lifecycle bug fixes within existing Prompts DB modules.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PromptsDatabase closes and removes SQLite connections automatically when worker threads exit without pinning FDs in _open_connections (#5254 C1)
- [x] #2 Evicted PromptsDatabase instances with no active readers close immediately without blocking behind another instance with an active long-lived request (#5254 C2)
- [x] #3 _get_thread_connection publishes thread-local conn and tracking atomically under _connections_lock and survives concurrent close_all_connections (#5254 I3)
- [x] #4 Shutdown/eviction paths never close borrowed handles synchronously, never publish in-flight inits after closing starts, never drop unborrowed handles on QueueFull/RuntimeError, and survive concurrent close_all_cached_prompts_db_instances (#5254 I4/I5)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 30/30 passed across test_prompts_db_deps_lifecycle.py + test_prompts_db_deps_error_mapping.py (including new tests for worker-thread exit FD release, head-of-line non-blocking eviction, concurrent close_all, and shutdown in-flight init); ruff diff-ratchet 0 findings, mypy diff-ratchet 0 new, guard_python_suppressions_and_todos PASS, bandit 0 new findings on touched lines.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed #5254 C1/C2/I3/I4/I5: added weakref.finalize on thread-local _ThreadConnectionGuard in PromptsDatabase so exited worker threads close and untrack SQLite handles immediately without pinning FDs in _open_connections; made _get_thread_connection publication atomic under _connections_lock; decoupled Prompts_DB_Deps eviction waiting from the FIFO close worker via _deferred_retirements to prevent head-of-line blocking behind long-lived requests; guarded in-flight init publication during shutdown, off-loop fallback closing on QueueFull/RuntimeError, and refcounted concurrent close_all_cached_prompts_db_instances. ADR required: no — targeted resource-lifecycle fixes within existing Prompts DB modules.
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
