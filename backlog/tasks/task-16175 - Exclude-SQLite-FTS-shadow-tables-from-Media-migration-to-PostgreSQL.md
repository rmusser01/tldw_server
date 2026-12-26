---
id: TASK-16175
title: Exclude SQLite FTS shadow tables from Media migration to PostgreSQL
status: Done
labels:
- backend-audit
- migrations
- media
- postgres
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Native pre-push for TASK-15721.1320 exposed an existing Media transfer failure on untouched dev bb6ffbec431b. The Content migration introspects `sqlite_master` as if all table rows are application tables. Its existing FTS suffix list misses `keyword_fts_content`, an FTS5 shadow table. The PostgreSQL transaction fails trying to delete from that nonexistent target relation. Use SQLite's catalog table types to exclude storage for virtual indexes while retaining ordinary table transfers and configured skips.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The existing native Content transfer test copies the original application rows and passes on PostgreSQL despite SQLite keyword FTS being present.
- [x] #2 Classifying real shadow tables skips derived storage without dropping ordinary tables whose names resemble that storage. Preserve existing explicit exclusions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on unchanged dev with the stock native regression test. PostgreSQL reports relation keyword_fts_content does not exist. This is the pre-push test prerequisite for TASK-15721.1320.
ADR required: no. This fixes native source catalog selection and retains the existing Media migration and PostgreSQL target definitions.
Dev reproduced the real PostgreSQL transfer failure and the isolated SQLite classification test saw generated FTS tables slated for copy. Using the native SQLite catalog fixed both. All 47 selected tests passed on Python 3.12 and 3.14, including native PostgreSQL transfer, with zero skips. Existing name and explicit exclusions remain available. Older SQLite engines without table-list metadata still use the historical name filters. The Media guide describes catalog-based exclusion. Differential Ruff and Bandit found no new diagnostics.
All 47 selected cases passed on each Python runtime with native PostgreSQL and SQLite, with no skips.
Published the verified follow-up against dev. https://github.com/rmusser01/tldw_server/pull/4515 remains In Progress pending merge.
Superseded by the existing open PR #4481 and its TASK-16166 Media migration record. Comparing the submitted branches showed that #4481 already handles native SQLite table types, rejects actual shadow storage, retains ordinary and external-content tables and has coverage for older SQLite layouts. Its canonical implementation is used for TASK-15721.1320's native gate. Duplicate PR #4515 was closed without merging. The underlying Media migration remains tracked by the existing #4481 record.
Renumbered the closed duplicate record because TASK-16167 is held by the earlier Chat options work in #4473. The canonical Media migration record is TASK-16166 in #4481.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Closed as a duplicate of the Media migration work already in #4481. Its existing task remains responsible for the repair pending merge.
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
