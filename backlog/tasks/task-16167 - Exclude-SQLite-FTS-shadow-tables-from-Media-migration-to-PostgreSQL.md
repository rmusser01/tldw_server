---
id: TASK-16167
title: Exclude SQLite FTS shadow tables from Media migration to PostgreSQL
status: To Do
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
- [ ] #1 The existing native Content transfer test copies the original application rows and passes on PostgreSQL despite SQLite keyword FTS being present.
- [ ] #2 Classifying real shadow tables skips derived storage without dropping ordinary tables whose names resemble that storage. Preserve existing explicit exclusions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on unchanged dev with the stock native regression test. PostgreSQL reports relation keyword_fts_content does not exist. This is the pre-push test prerequisite for TASK-15721.1320.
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
