---
id: TASK-17863
title: 'Fix retroactive Chat, Chat_Workflows, and Character_Chat regressions (#5286,
  #5361, #5290, #5283)'
status: Done
labels:
- bug
- chat
- character-chat
- retro-review
- backend
references:
- tldw_Server_API/app/core/Chat/completion_pipeline.py
- tldw_Server_API/app/core/Chat/streaming_pipeline.py
- tldw_Server_API/app/core/Chat/completion_execution.py
- tldw_Server_API/app/core/Chat_Workflows/service.py
- tldw_Server_API/app/api/v1/endpoints/characters_endpoint.py
- tldw_Server_API/app/core/Character_Chat/modules/persona_exemplar_embeddings.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate four Important regressions surfaced by retroactive code reviews: preserve ChatBadRequestError (400) without poisoning circuit breakers during fallback provider param refresh (#5286), load Chat_Workflows run snapshot after idempotency-key replay lookup (#5361), guard character conflict import lookup/conversion inside try/except (#5290), and acquire anyio default thread limiter outside await_owned_worker in persona_exemplar_embeddings (#5283). ADR required: no — targeted bug fixes within existing module boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fallback provider param refresh re-raises ChatBadRequestError without recording provider circuit-breaker failures or converting 400 to 502/503 (#5286)
- [x] #2 Chat_Workflows respond_to_round fetches run snapshot after idempotency replay hit so concurrent replays never project stale state (#5361)
- [x] #3 characters_endpoint _build_conflict_import_response guards lookup/conversion inside try/except and reuses existing name-lookup row (#5290)
- [x] #4 persona_exemplar_embeddings.run_exemplar_worker acquires current_default_thread_limiter outside await_owned_worker so cancelled queued requests abort immediately (#5283)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 174 passed across test_persona_exemplar_embeddings.py (17/17), test_chat_service_fallback_credential_taxonomy.py, test_chat_workflows_service.py, test_characters_endpoint.py; ruff diff-ratchet (10 files, 0 new), mypy diff-ratchet (6 files, 0 new), guard_python_suppressions_and_todos PASS, embeddings_call_graph --worktree --enforce PASS (0 on-loop), bandit 0 findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed four retroactive Important regressions: preserved ChatBadRequestError (400) without poisoning fallback circuit breakers (#5286), loaded Chat_Workflows run snapshot after idempotency replay hit (#5361), guarded character conflict import lookup/conversion inside try/except with name-row reuse (#5290), and moved anyio default thread limiter acquisition outside await_owned_worker in persona_exemplar_embeddings (#5283). ADR required: no — targeted bug fixes within existing module boundaries.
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
