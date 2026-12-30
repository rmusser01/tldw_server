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
Addressed all Opus /requesting-code-review findings (0 Critical, 5 Important, 12 Minor): added _strip_think_tags handling closing-only </think> and unclosed <think> consistently as unscored, tightened _match_allowed_label to exact or single unambiguous label, reused _match_allowed_label in evaluate_qa3 with fail-closed error handling, added number-aware lookarounds and post-exact single-word non-attempts in SimpleQA, strengthened test_no_swallowed_assertions_ratchet.py to catch except AssertionError: pass and migrated baseline to _ceilings JSON convention (no_swallowed_assertions_baseline.json), tightened test_allowlists_sqlite.py and test_tts_endpoints.py, fixed ruff I001 in test_authnz_monitoring_repo_sqlite.py, removed dead _simple_tokens, added smoke-mu failure log step in ci.yml, reverted unrelated Jobs/manager.py baseline edit, and executed all 19 affected test files.
Neon review fixes: cleared TQT tautology_suspect in test_tts_endpoints.py, passed raise_on_error=True/input_is_literal_text=True in evaluate_qa3 and caught SummaryProviderError + Error: prefix strings, switched _match_allowed_label to longest-first alternation regex for overlapping multi-word labels, registered test_no_swallowed_assertions_ratchet.py in static_lint_suite.py DEV_STATIC_LINT_TESTS, guarded negative sign in SimpleQAEvaluation._whole_token_match, fixed generate_report unscored denominators, and added regression tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated net-new evaluation scoring, hollow/swallowed tests, and CI smoke gate issues off origin/dev (skipping PR #5422/#6030/#5409/#5121/#4937), added permanent AST lint ratchet (test_no_swallowed_assertions_ratchet.py), and resolved all Opus code review findings. Verified across all 19 test files with -p no:randomly (40 new eval tests, 19 ratchet tests, 8 test_mode ratchet, 93 eval_runner, 40 rag_evaluator, 45 recipe_rag, 21 api_endpoints, 52 tts_endpoints, 39 chat_metrics, 18 governor_redis, 15 character_properties, 14 chatbook, 5 media_versions, 4 allowlists, 2 jobs_ttl_sqlite, 1 authnz_monitoring, 1 qa3 — 0 failures), guard=0, ruff=0 new, mypy=0 new, Bandit=0 findings.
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
