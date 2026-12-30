---
id: TASK-18706
title: 'Consolidate 3 conflicting Retroactive Backend Findings PRs (#6046, #6030,
  #5995)'
status: In Progress
labels:
- embeddings
- rag
- evaluations
- vn-play
- rollup
- priority
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 5 high-priority rollup consolidating three conflicting ARMED retroactive findings PRs with zero overlap against open queue:priority PRs: #6046 (Embeddings/Vector/RAG/Jobs Important findings, TASK-17903), #6030 (Evaluations/Benchmarks/Warmup findings, TASK-17889), and #5995 (VN Play critical concurrency/query-plan/adapter regressions, TASK-17862). ADR required: no — consolidation rollup of already-scoped bugfixes preserving existing architecture.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 All 3 conflicting retroactive-findings PRs cleanly consolidated onto origin/dev with streaming A/B build and offset-bound invariants preserved
- [ ] #2 Static ratchets (guard, ruff, mypy, static_lint_suite, Bandit, OpenAPI, backlog format) pass with zero new findings
- [ ] #3 Targeted Embeddings, Jobs, RAG, Evaluations, Services, and VN_Play pytest suites pass
- [ ] #4 Pre-push code review passes with all Critical and Important findings resolved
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
