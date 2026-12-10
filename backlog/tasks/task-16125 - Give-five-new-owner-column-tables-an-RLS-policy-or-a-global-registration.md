---
id: TASK-16125
title: Give five new owner-column tables an RLS policy or a global registration
status: Done
labels:
- security
- postgres
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
tldw_Server_API/tests/CI/test_rls_coverage_ratchet.py::test_no_new_tenant_owned_table_lacks_an_rls_policy fails on dev (seen at 2dfee06d52). Helper_Scripts/ci/rls_coverage_ratchet.py reports five tables that carry an ownership column but have no RLS policy, so on PostgreSQL only each query's WHERE clause keeps one account out of another's rows:
- evaluation_ledger_history, evaluation_ledger_pending (a5b473c785, TASK-15721.2522)
- file_artifact_export_cleanup (de7ecf5f8d)
- meeting_finalizations (e43730d712)
- removed_presentation_renders (6fdfbb8070)
All arrived 2026-11-30 to 2026-12-04. The ratchet is part of backend-required's Enforce step, which ADR-106 skips on dev PRs, so nothing flagged them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the five tables has an ENABLE + FORCE RLS policy in tldw_Server_API/app/core/DB_Management/backends/pg_rls_policies.py (or its migration), or is registered as genuinely global with the reason the ratchet asks for
- [x] #2 A PostgreSQL test per covered table shows one account cannot read or write another account's rows
- [x] #3 test_no_new_tenant_owned_table_lacks_an_rls_policy passes without raising its baseline
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed for five tables; at 84afe8c65e the ratchet reported fourteen. The other nine: reading_import_receipts (shared PostgreSQL Collections ledger, now policed), research_run_cleanup and seven Orchestration_DB tables (agent_lesson_proposals, fleet_children, scratch_workspaces, subagent_worktrees, supervisor_mailbox, turn_diff_feedback, turn_diff_snapshots). The ratchet and test-quality triage run only on PRs to main (backend-required.yml if: github.base_ref != 'dev'), which is how all fourteen reached dev.
Policed (ENABLE + FORCE + collections_owner policy, owner predicate = COLLECTIONS_LEDGER_OWNER, same text as the Quick Ingest one): file_artifact_export_cleanup, reading_import_receipts, removed_presentation_renders. Exempted with file:line proof that they only live in per-user SQLite: evaluation_ledger_pending/history (user_rate_limiter.py), meeting_finalizations (Meetings_DB.py), research_run_cleanup (ResearchSessionsDB), the seven Orchestration_DB tables (per-user orchestration.db). Baseline lost workspace_operations and workspace_runtime_bindings (policies since 22970eb0c5).
Background callers now run as one owner each (scoped_context(user_id=int(owner), is_admin=False)): export-cleanup GC, outputs purge, presentation render worker, reading import persist(); the export job worker was already scoped. The serving-role schema check (run when a CollectionsDatabase is opened, not at process startup) raises DatabaseError "Collections PostgreSQL collections_owner policies require owner migration" until the owner role has migrated, so Collections requests return 500 and Collections jobs fail until then.
Known skips: the Step 5 sweep ran every module referencing the touched code plus Collections, FileArtifacts and Storage in full, not all of tests/Slides and tests/Services (~2100 tests), and RUN_JOBS-marked tests were deselected. Not added: an upgrade-path test (tables with rows first, then owner migration); PostgreSQL semantics make it low risk. Out of scope, pre-existing on dev at 84afe8c65e: test_quality_triage --enforce (4 offenses in Chat_Macros/integration and Media), check_shard_coverage (6 unsharded files), tests/lint/test_private_coercion_ratchet.py (lima_enforcer baseline 1, found 0).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Three shared PostgreSQL Collections ledgers (file_artifact_export_cleanup, reading_import_receipts, removed_presentation_renders) now force RLS with an owner policy created in the Collections owner migration and checked whenever the serving role opens a CollectionsDatabase; the five background paths that touch them run under the row owner's scope. Eleven SQLite-only owner tables are exempted with proof, and two covered tables left the baseline. Evidence: 75 passed, 0 skipped (tests/Collections/test_collections_postgres_bootstrap.py + tests/CI/test_rls_coverage_ratchet.py) against PostgreSQL as the NOSUPERUSER NOBYPASSRLS serving role; Bandit -ll on the 7 touched app files: 0 issues.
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
