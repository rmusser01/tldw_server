---
id: TASK-18637
title: Repair VN slot matrix batching test for the pack capacity check
status: Done
labels:
- tests
- vn-assets
references:
- tldw_Server_API/tests/VN_Assets/test_vn_asset_packs_db.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
test_matrix_batches_reads_in_creation_order fails on dev: it does not count the single pack capacity query in create_slots_for_matrix, and its 501-slot case exceeds the default 300-item limit. Repair the test without changing application code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test proves two reads per lookup batch plus exactly one capacity read, and still covers more than one batch
- [x] #2 The test still proves creation order and dependency resolution
- [x] #3 All of test_vn_asset_packs_db.py passes with no application code changed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: the batching commit 56745779cde (TASK-15721.1382) was written on 2026-12-15, before the capacity check 01a8fa379b4 (TASK-15721.1378/1379) landed on 2026-12-19, and was rebased over it on 2026-12-23 without a textual conflict, so the test kept its old expectations. The application code is correct: one constant-cost capacity query runs before the batched reads, and the service passes its own item_limit.

ADR required: no. Test-only repair; no design decision.

Verification on dev 6271160da0b: before the change the 21-1 and 501-2 cases fail; after it all 110 tests in test_vn_asset_packs_db.py pass (run as two parallel halves, 51 + 59). With _SLOT_LOOKUP_BATCH_SIZE forced to 1 both non-empty cases fail, so unbatched reads are still caught. run_local_ci.py --fast --no-pytest passes; Bandit skipped (test file only).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
test_matrix_batches_reads_in_creation_order now passes item_limit=size, so the 501-slot case still covers two batches, and asserts one capacity read separately from two reads per batch. Order and dependency assertions are unchanged. No application code changed.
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
