---
id: TASK-16150
title: Eval sample whose retrieval embedding fails is scored without context
status: To Do
created_date: 2026-12-10 07:26
labels:
- evaluations
- rag
- follow-up
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In an evaluation (no credential runtime), a non-refusal embedding failure in a sample's Media DB vector search returns [] (database_retrievers _retrieve_vector handlers), so the sample is scored against no retrieved context. Owner rule: a failed model call is unscored and out of every average. Refusals already fail the run (TASK-13950.222 PR K). Found in PR K design (R10).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A sample whose retrieval embedding call fails is recorded as a sample error and excluded from every average
- [ ] #2 A test pins it with a stubbed embedding failure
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
