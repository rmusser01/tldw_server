---
id: TASK-18266
title: Rebuild claims without a transaction around review notifications
status: To Do
labels:
- claims
- database
- data-loss
dependencies:
- TASK-18265
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
rebuild_claims_for_media calls store_claims inside its own transaction, and store_claims also records and dispatches review notifications. Delivery can start before the commit and find no notification rows, and on PostgreSQL a failed notification write rolls the new claims back while the rebuild reports ok with an inserted count. Use store_claims(replace=True) instead. Builds on TASK-18265 (PR 6071) and must merge after it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A failed notification write keeps the rebuilt claims on SQLite and PostgreSQL
- [ ] #2 Review notifications are dispatched only after the rebuilt claims are committed
- [ ] #3 A failed rebuild raises and leaves the old claims active
- [ ] #4 A rebuild that finds no claims still clears the old ones
- [ ] #5 The rebuild still reports how many claims it deleted and inserted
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
