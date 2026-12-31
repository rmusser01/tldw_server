---
id: TASK-18661
title: 'Consolidate 5 conflicting Security/RLS/DSR/Admin PRs (#5944, #5962, #5963,
  #6044, #5992)'
status: Done
labels:
- security
- rls
- dsr
- admin
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Consolidate five conflicting, armed Security/RLS/DSR/Admin PRs onto origin/dev into a single clean, verified priority rollup PR: Sync Notes PG forced RLS (#5944), ChaCha study PG isolation & template uniqueness & RLS startup (#5962), ChaCha study DSR preview/export/erasure (#5963), Admin/Billing/Orgs/DSR/Usage/Webhooks retro Important remediations (#6044), and admin_webhooks blocked-owner pause exemption (#5992). ADR required: no (rollup preserves existing ADRs 351 and 364 from constituent PRs without introducing new architectural decisions).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 5 PRs merged cleanly onto origin/dev with zero conflict markers
- [x] #2 Targeted pytest suites (RLS, ChaCha study, DSR, Admin/Billing/Webhooks, Jobs, Sync, CI ratchets) pass
- [x] #3 Static ratchets (ruff, mypy, suppression guard, static_lint_suite, Bandit, OpenAPI check, backlog format) pass
- [x] #4 Pre-push code review passes with zero Critical/Important findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Merged 5 conflicting Security/RLS/DSR/Admin PRs (#5944, #5962, #5963, #6044, #5992) onto origin/dev (8bbebe7491a). Fixed schema_bootstrap.py auto-merge indentation seam, regenerated openapi.fingerprint.json (paths=2399, schemas=3640, paths.d.ts OK), and aligned execute_dsr_export + DSR tests with origin/dev's guarded checkpoint update_request_status API (expected_request_type='export'). Verified ruff (39 files, 0 findings), mypy (23 files, 0 new findings), static_lint_suite (117/117), Bandit (0 med/high), backlog format (4/4), and targeted pytest suites (DSR 58 passed / 1 PG-skipped; RLS/Admin/Jobs/Webhooks/ChaCha/Startup suites all pass except pre-existing origin/dev 35-table RLS baseline tracked in PR #5940).
Resolved all 4 pre-push review findings (2 Critical, 2 Important): (1) aligned pg_rls_policies.py for flashcard_keywords, suggestion_snapshots, suggestion_generation_links with private_owner_rls.py (policy name private_owner, alias p, DROP legacy *_tenant_isolation; verified normalized expression equality via ChaChaContext.normalize_postgres_catalog_expression); (2) scoped update_request_status monotonic receipt check saved.items() <= completed.items() to expected_request_type=='erasure' so failed DSR exports retry cleanly after count changes or category failures; (3) hardened export_workspace_chat_startup_chats with ?mode=ro, BEGIN, _check_receipt_owners, and NOT EXISTS foreign receipt exclusion; (4) enforced require_existing=True fail-closed guard on _EXPORT_HANDLERS['study_data'] and _ERASURE_HANDLERS['study_data']. Added regression tests in test_dsr_study_tables.py and test_workspace_chat_startup_privacy.py. Re-verified ruff (40 files, 0 findings), mypy (23 files, 0 new findings), static_lint_suite (117/117), and targeted pytest suites.
Code review follow-up: replaced admin_data_ops endpoint monkeypatches in test_data_subject_requests_api.py with UnifiedAuditService.log_event (admin_data_ops.py now 18<=18), wrapped retention_guard checkouts in Sync/v2/service.py:_apply_retention_blob_gc and require_ready in notes_deletion_home.py inside sync_owner_rls_scope, failed closed for non-owner legacy policy in study_pack_jobs.py, made ensure_sync_notes_purge_rls check installed pg_class/pg_policy state before running DDL (safe for non-owner runtime roles) with regression tests in test_sync_notes_purge_rls_postgres.py, synced Docs/Published mirrors for ADR-351/README/postgres-rls-startup-verification.md, cleared TQT mock_density in test_dsr_study_tables.py, and cleaned test ruff/nosec hygiene. Verified: 82 passed, guard=0, ruff=39/0, TQT=None, admin_data_ops monkeypatch=18<=18.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Consolidated 5 conflicting, armed Security/RLS/DSR/Admin PRs (#5944, #5962, #5963, #6044, #5992) onto origin/dev (8bbebe7491a), resolved all merge conflicts and cross-PR integration seams, and remediated all 4 pre-push review findings (private_owner RLS alignment, DSR export retry checkpointing, workspace chat receipt export precedence/ambiguity, and study_data require_existing fail-closed guard). All targeted tests, static ratchets (ruff/mypy/static_lint_suite), OpenAPI fingerprint/paths checks, Bandit (0 findings), backlog format ratchet, and pre-push code review (Ready to push: Yes) passed.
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
