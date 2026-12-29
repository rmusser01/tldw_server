---
id: TASK-16437
title: Batch native storage reads for standalone admin user exports
status: Done
labels:
- admin-ui
- performance
- storage
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16073.88 measured 1, 100, 500 and 1,000 calls to StorageQuotaService.native_usage for 1, 100, 500 and 1,000 exported users at both local fixture sizes, including with quotas off. admin_users_service.export_users calls with_resolved_storage_quota per row, opening a new SQLite connection per native usage lookup. This is distinct from the deployment profile in TASK-16435.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use bounded batch reads for native usage in both CSV and JSON user exports. Verify query counts at 1 and 1,000 rows, preserving authorization, filters and ordering.
- [x] #2 Compare zero, legacy, native and mixed usage totals and resolved quotas to current single-user results on SQLite and PostgreSQL. Re-run TASK-16425 and record before/after measurements.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The TASK-16073.88 benchmark and the PostgreSQL regression reproduced 1,000 separate native ledger reads for 1,000 rows. The new query groups up to 500 current IDs with matching UUID and active reservation state. After the fix SQLite measured 1/1/1/2 ledger reads at 1/100/500/1,000 rows at both scales. At 10,001 scoped owners the 1,000-row CSV went from 13,444 ms to 68 ms and JSON from 7,067 ms to 54 ms. These are single warm local observations under variable host load. No deployment SLO inferred.
58 focused tests passed with no skips including SQLite, PostgreSQL, quota resolver, admin sanitization and storage cases. Covered order, mixed legacy/native usage, quota values, CSV, JSON, missing and invalid aggregates. Ruff lint and formatting in changed areas passed. Two services retain unrelated formatter differences. Bandit passed with 12 pytest assertion B101 annotations. ADR required: no. Exercises existing contracts without changing architecture or CI policy (ADR-106).
Renumbered from TASK-16432 for PR #5073 to avoid a collision with the merge queue.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Batch native quota reads for user exports while preserving per-user quota resolution, returned order and failure handling. See TASK-16435 for deployed performance.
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
