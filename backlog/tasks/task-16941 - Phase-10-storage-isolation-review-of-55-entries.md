---
id: TASK-16941
title: Phase 10 storage isolation review of 55 entries
status: Done
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue TASK-16940. Review invitation redemption, password history, sync authorization, background workers and cross-store references.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reconcile all 55 Phase 9 follow-ups
- [x] #2 Repair confirmed gaps with regression tests
- [x] #3 Record verification and remaining checks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-017, ADR-048 and ADR-085 govern existing scoped access, upload expiry and membership transactions. No new authority model. Plan IMPLEMENTATION_PLAN_phase10_storage.md.
Invitation capacity and redemption are atomic with membership, password reset claims and history share a transaction, and sync keys recheck ownership and active devices. SQLite and PostgreSQL invitation and sync regressions passed. Verifying worker and cross-store changes.
Register reconciled to 55 names with 12 changed, 27 scoped, 2 internal and 14 follow-ups. Additional repair for export jobs without authoritative owners. Verified the legacy companion string owner path and updated highlight fixtures to use owned items. Final focused test runs pending.
Final tracing and tests resolved 13 of the 14 provisional follow-ups. Tests cover foreign plan references on both databases and interrupted pack import, wrong-owner restart and retry cleanup. Register now records 12 changed, 40 scoped, 2 internal and one deployment check on watchlist notification delivery. Coverage excludes physical power loss and automatic recovery of orphan files.
Watchlist follow-up includes settings response hardening. Regression reproduced a returned destination and now passes for GET, PUT, mask round-trip and clearing. Monitoring permission and routing tests passed (21 and 29). Confirm actual file and webhook audience in deployment.
688 distinct targeted cases passed across runs, including fixture PostgreSQL reruns and the 36 file cases. All initial failures resolved in targeted reruns. Compile and whitespace checks passed. Touched-scope Bandit excluding B101 and Ruff found no additions against 345f4275016. Baseline findings remain. Full suite and production verification excluded. See Docs/Operations/Phase_10_access_review.md and Docs/Operations/phase10_table_review.csv.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reviewed 55 entries. Twelve changed, 40 scoped, two internal. One monitoring deployment check remains after masking webhook responses. No historical data cleanup, external key rotation or rollout. No new ADR needed.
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
