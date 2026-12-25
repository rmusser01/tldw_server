---
id: TASK-17873
title: Keep ChromaDBManager alive across workflow cache operations and sanitize ChromaError
  (#5153)
status: Done
labels:
- backend
- workflows
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Retroactive code review of PR #5153 found Critical use-after-close in Workflows/adapters/control/state.py: _get_workflow_cache_collection returns only collection, causing ChromaDBManager.__del__ to immediately close GuardedClient before delete/get/upsert run in persistent ChromaDB mode (breaking run_cache_result_adapter). Plus Important findings: ChromaError is uncaught on collection.get/upsert/query, query.py relies on GC instead of deterministic manager.close(), invalidate returns inconsistent pre-delete error shapes & omits delete logging, and explicit cache_collection=None/'' falls back to the user's default media-embeddings collection. ADR required: no (restores GuardedClient lifecycle and error sanitization invariants).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Hold ChromaDBManager open across run_cache_result_adapter and run_semantic_cache_check_adapter and close deterministically in finally
- [x] #2 Include ChromaError in _STATE_ADAPTER_EXCEPTIONS and _QUERY_ADAPTER_EXCEPTIONS so get/upsert/delete/query never leak raw ChromaDB exceptions
- [x] #3 Normalize invalidate pre-delete error shape + delete logging in state.py and guard empty/None cache_collection in query.py
- [x] #4 Add regression tests covering GuardedClient lifecycle on persistent ChromaDBManager, ChromaError sanitization on get/upsert/query, and single-user semantic cache isolation
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed workflow cache ChromaDBManager/GuardedClient lifecycle leak across control/state.py and rag/query.py (including BaseException cleanup on get_or_create_collection failure), added ChromaError sanitization, normalized all invalidate pre-delete errors (including missing_cache_key), and handled cache_collection=None/empty fallback. Verified 179 passed across test_workflow_cache_owners.py, test_control_adapters.py, test_rag_adapters.py, test_semantic_cache_admin_denial.py, test_semantic_cache_embeds_via_batch_function.py, and test_workflow_adapters_user_scope.py, plus 0 new ruff/mypy/guard/bandit findings. ADR required: no.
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
