---
id: TASK-18316
title: Stop rebuilding the whole claims index before every SQLite claims search
status: To Do
labels:
- claims
- database
- sqlite
- performance
dependencies:
- TASK-18272
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
search_claims runs FTS5 'rebuild' before every SQLite search. That rewrites the whole claims index inside a write transaction for each read, makes searches wait for the writer slot, and indexes deleted claims again. The claims_ai, claims_au and claims_ad triggers already keep the index current, and TASK-18272 repairs indexes earlier versions damaged. Remove the rebuild, let search use a read transaction, and keep search working when the index is missing or damaged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A SQLite claims search does not write to the database and works while another connection holds the write lock
- [ ] #2 Search finds active claims and never returns deleted ones, using the index the triggers maintain
- [ ] #3 Search still finds claims when claims_fts is missing or damaged, and reopening the database refills an index that was missing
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
