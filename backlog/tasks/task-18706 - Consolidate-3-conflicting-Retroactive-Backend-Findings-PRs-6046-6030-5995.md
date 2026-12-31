---
id: TASK-18706
title: 'Consolidate 3 conflicting Retroactive Backend Findings PRs (#6046, #6030,
  #5995)'
status: Done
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
- [x] #1 All 3 conflicting retroactive-findings PRs cleanly consolidated onto origin/dev with streaming A/B build and offset-bound invariants preserved
- [x] #2 Static ratchets (guard, ruff, mypy, static_lint_suite, Bandit, OpenAPI, backlog format) pass with zero new findings
- [x] #3 Targeted Embeddings, Jobs, RAG, Evaluations, Services, and VN_Play pytest suites pass
- [x] #4 Pre-push code review passes with all Critical and Important findings resolved
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Code review follow-up: removed direct os.getenv from startup_evaluations_warmup.py (delegate to load_content_db_settings), extracted _execute_and_validate_generation_call from VNPlayService.execute_script_generation_call and reloaded generation/request/revision under lock in regenerate/activate, patched benchmark_registry/benchmark_loaders directly in test_evals_benchmarks_retro_fixes.py, added test_embeddings_rag_retro_fixes.py to full_suite_shards.yml and cleared its TQT stub_injection flag, added pytestmark=unit + Iterator annotation in test_vn_play_retro_regressions.py, and handled None/dict donor metadata symmetrically in Evaluations_DB.claim_reusable_abtest_arm. Verified: 23 passed, shard coverage OK, guard=0, ruff=33/0, TQT=None, 0 PR-touched AST ratchet hits.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Consolidated 3 conflicting ARMED retroactive backend findings PRs (#6046 Embeddings/RAG/Jobs, #6030 Evaluations/Benchmarks/Warmup, #5995 VN Play Critical) onto origin/dev with zero code overlap against open queue:priority PRs. ADR required: no (rollup of already-scoped bugfixes preserving existing architecture). Resolved 3 merge conflicts (Jobs/manager.py, embeddings_abtest_service.py, VN_Play/service.py), refreshed openapi.fingerprint.json, and addressed all Important pre-push code review findings I1-I3 plus M1/M3/M4 (e55dc24d27e) with regression tests. Verified: guard OK, ruff 33/0, mypy 23/0, static_lint_suite 117/117, Bandit 0 findings, OpenAPI fingerprint+paths OK, backlog ratchet 4/4, 10 targeted suites (173 passed, 5 PG-skipped), full tests/VN_Play/ (301 passed), and post-review reruns (all green). Reviewer sign-off: Ready to push: Yes.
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
