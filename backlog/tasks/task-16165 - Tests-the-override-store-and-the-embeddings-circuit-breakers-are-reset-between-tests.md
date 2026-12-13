---
id: TASK-16165
title: 'Tests: the override store and the embeddings circuit breakers are reset between
  tests'
status: To Do
created_date: 2026-12-10 19:03
labels:
- tests
- embeddings
- follow-up
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-13950.222 PR L2's full-suite run (V1, -n 2). Two tests pass alone but fail after some other test on the same xdist worker: Embeddings_isolated/test_sync_loop_bridge.py::test_bridge_call_with_an_unloaded_store_fails_closed_without_touching_the_authnz_pool (an earlier test left _OVERRIDE_CACHE_HEALTHY True; the test is marked ambient_llm_provider_override_store) and Evaluations/unit/test_rag_judge_outcomes.py::test_negative_embedding_cosine_is_a_bounded_observation (its engine stub is never reached; likely the process-wide embeddings_openai circuit breaker, which no conftest resets). Logs: the L2 final-fix report, section V1.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A conftest fixture restores the LLM provider override store's health flag and cache after each test that changes them
- [ ] #2 A conftest fixture resets the process-wide embeddings circuit breakers after each test
- [ ] #3 Both named tests pass after every other test in Embeddings_isolated and Evaluations/unit on one worker (shown with -p no:randomly and a fixed order that failed before)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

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
