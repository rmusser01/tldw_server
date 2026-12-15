---
id: TASK-15980
title: Retire the LLM_EMBEDDINGS_NATIVE_HTTP_* flags
status: To Do
labels:
- embeddings
dependencies:
- TASK-13950.228
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
LLM_EMBEDDINGS_NATIVE_HTTP_OPENAI, _GOOGLE and _HUGGINGFACE only gate the adapters' synchronous embed (used by Notes semantic indexing) now that LLM_EMBEDDINGS_ADAPTERS_ENABLED is retired (TASK-13950.228). Decide whether Notes should call the async path, then remove the flags, their docs and tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No code, config or doc reads LLM_EMBEDDINGS_NATIVE_HTTP_OPENAI, _GOOGLE or _HUGGINGFACE; the CHANGELOG lists them as removed and the env-var baselines drop them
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
