---
id: TASK-16125
title: Give five new owner-column tables an RLS policy or a global registration
status: To Do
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
- [ ] #1 Each of the five tables has an ENABLE + FORCE RLS policy in tldw_Server_API/app/core/DB_Management/backends/pg_rls_policies.py (or its migration), or is registered as genuinely global with the reason the ratchet asks for
- [ ] #2 A PostgreSQL test per covered table shows one account cannot read or write another account's rows
- [ ] #3 test_no_new_tenant_owned_table_lacks_an_rls_policy passes without raising its baseline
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
