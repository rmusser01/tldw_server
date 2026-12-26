---
id: TASK-18272
title: Stop deleting claims from the SQLite search index twice
status: To Do
labels:
- claims
- database
- sqlite
- bug
dependencies:
- TASK-18265
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
soft_delete_claims_for_media sends claims_fts a second delete for every claim a media item ever had, after the claims_au trigger already removed them. FTS5 subtracts the rows twice until it reports 'database disk image is malformed'; then another media item can no longer replace its claims and stays stuck on 'Claims could not be saved.' Remove the extra delete and repair indexes earlier versions left damaged, once per database.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reprocessing two media items repeatedly on real SQLite keeps succeeding
- [ ] #2 A database whose claims index was damaged by an earlier version recovers when it is next opened, and the repair does not run on later opens
- [ ] #3 Claim search still finds active claims and does not return deleted ones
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
