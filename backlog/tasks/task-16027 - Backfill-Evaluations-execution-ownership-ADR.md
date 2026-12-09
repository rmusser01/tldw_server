---
id: TASK-16027
title: Backfill Evaluations execution ownership ADR
status: Done
labels:
- docs
- adr
- evaluations
references:
- https://github.com/rmusser01/tldw_server/pull/4386
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve INV-014 by confirming how core evaluation runs and queued recipe runs execute in current dev and documenting the supported ownership boundary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Trace both entry points through execution and identify boundary caveats.
- [x] #2 Record the current ownership split and link the inventory, module guide, historical plan, and published docs.
- [x] #3 Verify focused execution tests and documentation mirrors.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. Docs/ADR/135-evaluations-execution-ownership.md will record the current execution boundary under ADR-003, complementing ADR-015 and ADR-120. The requester approved a backfill conditional on implementation evidence. Plan: trace API and worker paths, record the bounded decision and links, then verify and review.
Reviewed the mounted core runs CRUD route, UnifiedEvaluationService.create_run and cancel_run, EvaluationRunner task registry and progress, recipe launch and enqueue, WorkerSDK handler, and both startup modes at b57e7aa8d5. Supported split: core runs execute as local tasks; Jobs claims and retries recipe execution; Evaluations keeps the recipe run record and report. Documented the limits of core task cancellation, recipe worker flags, separate writes, and recipe state synchronization.

Verification from repository root with the project environment active:
```bash
source .venv/bin/activate
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python -m pytest -p pytest_asyncio.plugin -q \
  tldw_Server_API/tests/Evaluations/unit/test_eval_runner.py \
  tldw_Server_API/tests/Evaluations/unit/test_unified_evaluation_service_mapping.py \
  tldw_Server_API/tests/Evaluations/test_recipe_runs_jobs_worker.py \
  tldw_Server_API/tests/Evaluations/integration/test_recipe_runs_api.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python -m pytest -p pytest_asyncio.plugin -q \
  tldw_Server_API/tests/Docs/test_docs_published_refresh.py \
  -k 'not refresh_replaces_clean_and_stale_destinations_deterministically and not refresh_preserves_committed_destination_when_backup_cleanup_fails'
```

Execution tests: 153 passed, 7 warnings. Documentation tests: 32 passed, 2 deselected, 8 warnings. Both exclusions compare the whole generated docs tree against committed mirrors and are affected by existing Postgres_Migration_Guide.md drift. A generated snapshot differs from the committed mirrors only at that untouched file. Six scoped mirrors matched their canonical docs byte-for-byte, 31 added link targets resolved, and previously accepted ADR files were untouched. Bandit is inapplicable to Markdown-only changes.
Independent review verified the active startup spec and shipped sidecar inventory, retry exhaustion versus the recipe record, late result writes after database-only cancellation, and persisted failure on worker-disabled launch. Incorporated these caveats and regenerated the ADR mirror. Post-review link verification supersedes the earlier count: 33 targets across source and published docs.
Targeted re-review cleared all four findings. The post-review publishing run passed 32 tests with 2 deselected and 8 warnings. The six mirrored documents and 33 added links were rechecked.
Rebased PR #4386 onto dev at 0bb24c6813. Resolved the ADR index conflict by retaining ADR-127 before ADR-135 and regenerated the matching published index and ADR-127 page. Verified the merged TASK-15075 correction in both reconciliation copies. Publishing checks passed (32 passed, 2 deselected, 6 warnings). Two whole-tree comparisons were excluded because seven unrelated dev pages differ from their published mirrors. The scoped ADR pages are byte-identical and the whitespace check passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Recorded ADR-135 and resolved INV-014 with the verified execution ownership split. Linked the inventory, source design, module guide, and published mirrors.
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
