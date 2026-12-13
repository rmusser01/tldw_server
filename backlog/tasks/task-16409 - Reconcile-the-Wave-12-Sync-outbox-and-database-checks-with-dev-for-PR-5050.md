---
id: TASK-16409
title: Reconcile the Wave 12 Sync outbox and database checks with dev for PR 5050
status: In Progress
labels:
- sync
- review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The queue removed https://github.com/rmusser01/tldw_server/pull/5050 after #4812 landed. Rebase the outbox commits alone, regenerate the API fingerprint and verify the combined migration and store contracts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Keep the merged Notes Graph work intact and regenerate the API contract from the rebased server.
- [ ] #2 Run the affected SQLite and PostgreSQL checks, including the existing FlashcardStore manifest test, without weakening any assertions.
- [ ] #3 Record the separate #4766 migration conflict and verify no new static findings from integration.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan in Docs/Development/2026-11-12-ux-burndown/wave12-log.md. The original 25 test modules passed 669 cases. Reproduced the missing SQLite query method on #5049 and in the combined trial. TASK-16402 tracks that correction. ADR assessment: no new architectural decision for this rebase. Retain the applied-capture model of Docs/Design/2026-10-04-d7-sync-v2-native-history.md section 4.2, ADR-080 for PostgreSQL operation ownership and ADR-069 for the generated contract. The separate compound mutation protocol in ADR-034 stays unchanged.
The combined trial against #5049, #4541 and #4658 reproduced the split-manifest failure, then passed 174 checks with the TASK-16402 correction. The comparison with dev found two unsorted test imports, the blanket catch in the test cause factory and Bandit B311 on the startup delay. Use SystemRandom for the one startup delay and set the test cause directly.
All 113 affected service and drain tests passed, including PostgreSQL, transient errors and the first wait. The 55-file combined trial has the same Ruff and non-assertion Bandit diagnostics as dev. #4766 cannot read a v93 SQLite catalog produced by #5050. Its divergent-history migration also claims PostgreSQL v99. Hold #4766 until both upgrade paths preserve outbox entries and the historical pin catalogs. No migration renumbering in this PR.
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
