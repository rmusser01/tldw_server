---
id: TASK-16987
title: Restore empty ChaCha database recovery and repair three tests failing on dev
status: In Progress
labels:
- tests
- chachanotes
references:
- https://github.com/rmusser01/tldw_server/pull/5955
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three tests fail on unmodified dev. Schema history checks now run before the recovery that rebuilds a database holding only its current version marker, so that database can no longer start. The newer-schema test expects the message from before the early check. Two recent changes added delegated ChaCha calls above the reviewed ceilings. The fourth known failure, the MCP publish workflow pin, is covered by TASK-16930.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A SQLite database holding only the current version marker is rebuilt on open
- [x] #2 A current-version database with missing core tables and any other user table is still refused and left unchanged
- [x] #3 The newer-schema test checks the refusal and both versions
- [x] #4 The two added calls use their stores and no ceiling is raised
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-152 already defines the two published catalogs, and this restores the documented recovery in front of its checks. Overlap checked on 2026-12-21 across open PRs: TASK-16930 (PR 5930) covers the MCP publish workflow pin. PRs 5860 and 5340 change the delegated-call baseline but neither added call.
Local runs on 2026-12-21: 1,553 of 1,556 selected tests passed. One failure came from this change, because the notes task tests' stand-in database had no note_store. It is fixed. The other two also fail on unmodified dev at fb779f3f39b and are not covered here: test_charactersragdb_surface_does_not_grow and test_migration_v31_to_v32_backfills_assistant_identity_for_legacy_rows.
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
