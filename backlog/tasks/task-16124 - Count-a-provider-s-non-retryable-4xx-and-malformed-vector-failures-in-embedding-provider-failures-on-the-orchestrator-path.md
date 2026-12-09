---
id: TASK-16124
title: Count a provider's non-retryable 4xx and malformed-vector failures in embedding_provider_failures
  on the orchestrator path
status: To Do
labels:
- architecture-review
- follow-up
- backend
- embeddings
dependencies:
- TASK-13950.223
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-13950.223 removed the legacy POST /embeddings flow. Legacy counted a provider's non-retryable 4xx reply and a wrong-vector-count reply as embedding_provider_failures_total reason http_<status>; the orchestrator path does not (the executor re-raises the 4xx before either record site; validate_vector_count runs outside EmbeddingProviderAttempt's try). Add a third hook at _EndpointEmbeddingExecutor.create's non-retryable 4xx re-raise and one around validate_vector_count in EmbeddingProviderAttempt. See the TASK-13950.223 review (I1).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A provider's non-retryable 4xx reply on POST /embeddings increments embedding_provider_failures_total{reason=http_<status>} once
- [ ] #2 A reply with the wrong number of vectors increments it once; a test seeded without each hook fails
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
