---
id: TASK-18268
title: 'Remediate net-new forensic audit Workstream C: Evaluations, benchmarks, and
  test/CI integrity'
status: Done
labels:
- audit
- evaluations
- testing
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate net-new P0/P1/P2 evaluation, benchmark, and test/CI integrity findings off origin/dev (skipping open PR overlaps #5422/#6030/#5409/#5121/#4937): configurable max_tokens + finish_reason=length unscored + think-strip + word-boundary label matching in eval_runner, fix SimpleQA scoring/boundaries/analyzer, fix RAGEvaluator lexical clamping and TEST_MODE fake embeddings, fix precision-only pairwise overlap and evaluate_qa3 max_tokens and qa_benchmark_helper default score, remove continue-on-error on multi-user Postgres smoke in ci.yml, fix unfailable try/assert/except tests and add AST lint ratchet in tests/lint/, and harden hollow/500-accepting tests with red-first regression tests. ADR check: ADR required: no — correctness fixes to evaluation scoring and CI test gates (ADR-015/ADR-324).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 eval_runner, SimpleQA, RAGEvaluator, pairwise overlap, evaluate_qa3, and qa_benchmark_helper fixed
- [x] #2 Unfailable assert-inside-except-Exception tests fixed and guarded by new AST lint ratchet in tests/lint/
- [x] #3 ci.yml multi-user Postgres smoke fail-closed and hollow/500-accepting tests hardened
- [x] #4 Red-first regression tests passing with 0 new ruff/mypy/bandit findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated net-new eval/benchmark and CI/test integrity findings off origin/dev (skipping PR #5422/#6030/#5409/#5121/#4937): configurable max_tokens + finish_reason=length unscored + think-strip + word-boundary labels in eval_runner, fixed SimpleQA/RAGEvaluator/pairwise-F1/evaluate_qa3/qa_benchmark_helper, removed continue-on-error on multi-user Postgres smoke in ci.yml, fixed 8 swallowed-assertion tests and 6 hollow/500-accepting tests, added AST lint ratchet test_no_swallowed_assertions_ratchet.py. Verified 28/28 new eval tests, 19/19 ratchet tests, 0 new ruff/mypy/bandit findings.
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
