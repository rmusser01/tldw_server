---
id: TASK-17040
title: Bring dispatch_run and Watchlists ensure_schema back under their size ceilings
status: Done
labels:
- backend
- lint
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both functions grew past their ceilings in function_size_baseline.json on dev (430 > 418 and 750 > 748), so test_function_size_ratchet fails for every branch. Trim them without raising a ceiling. The other three overruns are covered by TASK-16941.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 dispatch_run and WatchlistsDatabase.ensure_schema are at or under their existing ceilings, with no baseline row raised
- [x] #2 Both backends receive the same schema statements in the same order as before
- [x] #3 Review outcome audit events keep their actions and reason codes, checked by tests
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
dispatch_run: the three review-outcome audit events share one call and a status lookup table (430 -> 415, ceiling 418). ensure_schema: the deleted_sources and deleted_jobs DDL, written once per backend before, is one template with the id type filled in (750 -> 711, ceiling 748). It is still appended last because _watchlists_schema_present() treats deleted_jobs as the end of the schema. Running the old and new ensure_schema against a recorder gives the same statements in the same order on both backends.
ADR required: no (behaviour-preserving trim; no contract, schema or policy change).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Trimmed dispatch_run (430 to 415 lines) and WatchlistsDatabase.ensure_schema (750 to 711) under their existing ceilings. Same schema statements in the same order on both backends; review reason codes are now pinned by tests. test_function_size_ratchet still fails on dev for six other functions.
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
