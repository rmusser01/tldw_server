---
id: TASK-16909
title: Initialize the RAG evaluator for runner alias scoring
status: Done
labels:
- tests
- evaluations
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The runner test bypasses judge setup and fails before it checks duplicate metric aliases. Use normal offline initialization for this test only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The runner test reaches its original score, aggregate and pass threshold assertions with embeddings disabled.
- [x] #2 Alias and evaluator tests pass on dev and with PR #5121 without changing production behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced a missing judge_provider on dev and the #5121 integration. ADR-015 continues to govern evaluator integration. Test setup only, no new architecture decision.
Before the repair, both dev and #5121 failed the runner test before producing scores. With the normal constructor and embeddings disabled, all 147 focused checks passed on dev and all 193 integration checks passed with #5121 using seed 3053093439. Ruff removed an extra blank line in imports. Bandit reported only test assertions. No production, API or documentation changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Initialize judge state in the offline runner test. Keep the three stubbed metrics and original assertions on averaging, aggregate scores and the 0.35 threshold.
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
