---
id: TASK-17889
title: 'Remediate Evaluations, Benchmarks, and startup warmup retroactive findings
  (#4935, #4889, #4888, #4885, #4859)'
status: Done
labels:
- evaluations
- benchmarks
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix 10 Important retroactive review findings across Evaluations, Benchmarks, A/B vector reuse, and startup warmup (#4935, #4889, #4888, #4885, #4859). ADR required: no (bug fixes preserving existing evaluation and benchmark API contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix is_test_context() consistency in unified_evaluation_service.py (#4935) and broken list_active_scope_memberships_for_user patch in test_evaluation_request_auth.py (#4889)
- [x] #2 Fix benchmark_loaders chunking & simple_bench eval_data unwrapping, benchmark_api/evaluations_benchmarks 503/504 & empty filter handling, and qa_recipe_runner limit=0 (#4888)
- [x] #3 Avoid SQLite DB creation during PG startup evaluations warmup (#4885) and preflight A/B score-input binding + ignore mutable sharing metadata in claim_reusable_abtest_arm (#4859)
- [x] #4 Targeted pytest suites and ruff/mypy/guard/bandit checks pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review 48ef4bd7 fixes applied: updated 7 A/B build_collections_vector_only monkeypatch stubs to accept **kwargs (164/164 non-PG tests pass including all 46 previously failing A/B replay/retention tests), moved qa_recipe_runner limit<=0 short-circuit before filtering/shuffling, scoped benchmark_api/evaluations_benchmarks 503/504 catches tightly around load_benchmark_dataset_async, added stop.is_set() check before _open_source, failed closed on malformed pinned entries in preflight_abtest_score_inputs, pinned sqlite backend in test_warm_lazy_evaluations_managers_logs_and_reraises_guard_failures, ruff/mypy/guard/bandit 0.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed 10 Important retroactive review findings across Evaluations, Benchmarks, A/B vector reuse, and startup warmup (#4935, #4889, #4888, #4885, #4859): unified_evaluation_service.py is_test_context() parity, test_evaluation_request_auth.py list_active_scope_memberships_for_user patch fix, benchmark_loaders.py bounded 64KiB JSON chunking + simple_bench eval_data unwrapping, benchmark_api.py/evaluations_benchmarks.py 503/504/400 error mapping, qa_recipe_runner.py limit=0 early return, startup_evaluations_warmup.py skipping SQLite webhook warmup under PostgreSQL content backend, Evaluations_DB.py ignoring mutable sharing keys in claim_reusable_abtest_arm + preflight_abtest_score_inputs before arm rebuilds in embeddings_abtest_service.py. ADR required: no (bug fixes preserving existing contracts). Verified: 96 passed (4 PG-only skipped), ruff 11 files 0, guard PASS, bandit 0, mypy 8 files 0.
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
