---
id: TASK-17772
title: Bring workspace vector indexing within the repository's code limits before
  promotion to main
status: To Do
labels:
- ci
- rag
- jobs
dependencies:
- TASK-12020.45
updated_date: 2026-12-27 18:46
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The tests/lint ratchets run only for PRs that do not target dev. Current dev (f68165824d8) and PR 3020 are now merged into the branch. Against that base, TASK-12020.45 still adds these violations:

- 15 modules with new direct settings reads, mostly WORKSPACE_VECTOR_INDEX_ENABLED (test_env_read_ratchet). A typed section in core/config_sections would clear most of them.
- 3 import directions: core.DB_Management to core.Embeddings (4 statements), core.DB_Management to core.RAG (7, baseline 6), core.Workspaces to api.v1.API_Deps (1). They show up in test_layering_contract, test_db_management_logic_imports and test_core_to_api_import_boundary. Only the last test passes without this work.
- 2 endpoint monkeypatch counts: jobs_admin.py 4 (ceiling 2) and workspaces.py 7 (ceiling 1).

Already cleared: function sizes, the undocumented setting and two stale endpoint-scope exceptions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With current dev merged, tests/lint reports no violation caused by TASK-12020.45 files, without raising a limit
- [ ] #2 guard_python_suppressions_and_todos.py reports no suppression without a reason in the vector indexing tests
- [ ] #3 test_test_quality_ratchet.py reports none of the six entries that TASK-12020.45 added, without raising the baseline
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-27, after merging dev 23e8606b746: tests/CI/test_test_quality_ratchet.py (also skipped for PRs into dev) lists 75 entries. These six come from this branch: test_chromadb_delete_by_filter.py mock_density 1, test_vector_compactor.py mock_density 2, Jobs/test_workspace_vector_worker_matrix.py mock_density 1, Workspaces/test_workspace_vector_acceptance.py tautology_suspect 1, test_workspace_vector_command_api.py status_only 1, test_workspace_vector_provider.py mock_density 6. The other 69 are already on dev. Clear the six here too (criterion 3). rls_coverage_ratchet.py lists the same 44 tables on dev; none are from this branch.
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
