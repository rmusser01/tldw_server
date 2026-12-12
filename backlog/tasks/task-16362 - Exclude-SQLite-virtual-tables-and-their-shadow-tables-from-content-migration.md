---
id: TASK-16362
title: Exclude SQLite virtual tables and their shadow tables from content migration
status: In Progress
labels:
- db-management
- migration
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The content SQLite-to-PostgreSQL migration mistakes internal FTS5 backing tables for application-owned tables and aborts on a PostgreSQL target without those SQLite internals.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Copy ordinary application tables and their rows, including names resembling FTS5 internals, while excluding SQLite virtual and shadow tables independent of their names.
- [x] #2 Verify transactional rollback and resource cleanup on a failed copy and run the full migration CLI integration module against PostgreSQL.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce the native failure on pristine dev, drive classification from the SQLite catalog and test lookalike application tables, then validate rollback and imports on PostgreSQL under Python 3.12 and 3.14. ADR assessment: no new ADR. This repairs source catalog discovery within the existing content migration contract.
Reproduced the native content import failure on untouched dev abf356d739c4. The old importer used sqlite_master's coarse table type plus global FTS name suffixes. It attempted to delete SQLite FTS5 backing tables in PostgreSQL and could omit unrelated application data.
Discovery now reads SQLite's shadow table inventory on SQLite 3.37+, excludes virtual zero-root-page parents, and preserves the source's creation order before dependency sorting. On older SQLite, the catalog path recognizes the backing tables of the actual FTS3/4/5, RTree/rtree_i32 and Geopoly virtual parents. The parser distinguishes quoted table names and comments from USING/FTS options. SQLite itself labels an ordinary table named <virtual>_content as shadow even when the FTS definition delegates content storage externally; the importer retains that table and its rows. Explicit skip lists still apply.
TDD evidence: the pre-fix native content transfer and both new copy/rollback controls failed. A simulated SQLite 3.35 connection without pragma_table_list failed before the compatibility path. Both legacy and modern catalog controls initially lost an actual external FTS content table, then passed. Existing scoped truncation ordering also passed after preserving source creation order. Test fixtures now drop the isolated PostgreSQL database on success and failure, and the rollback control observes a closed migration pool and unchanged prior target rows after a real PostgreSQL CHECK refusal.
Verification: all 38 migration CLI integration cases plus all 13 migration-tools cases passed on Python 3.12 and Python 3.14 with the repository's temporary native PostgreSQL fixture (51 per interpreter, no skips). Changed-scope Ruff and Bandit reported no new production findings; raw Bandit found zero issues in the importer. git diff --check passed. ADR assessment: no new ADR is needed for catalog discovery within the existing SQLite-to-PostgreSQL migration boundary. Pre-3.37 catalog behavior was tested using a real SQLite connection that rejects the unavailable catalog API; third-party virtual modules with custom shadow names on those old runtimes remain outside the built-in fallback.
Parent independent verification also passed all 51 migration cases per Python runtime. The grouped PR covers 162 distinct migration, workflow, route and isolation tests on each runtime.
Implementation and native controls verified on both runtimes. Keep In Progress until the grouped migration PR lands on dev.
Verified implementation and regression coverage are published in https://github.com/rmusser01/tldw_server/pull/4481. In Progress pending merge.
The migration prerequisite shared by #4481 and #4516 was numbered TASK-16166, also used for unrelated MkDocs work in #4456. Rechecking the migration of application tables when optional FTS storage is disabled.
Eight tests reproduced loss of application tables named like disabled FTS docsize storage on the current and legacy catalog paths. Retain these tables for FTS3, FTS4 with matchinfo=fts3, and FTS5 with columnsize=0. Managed storage remains excluded. The 21 migration tools tests and 38 CLI integration tests passed on #4481 with PostgreSQL required. No new Ruff or Bandit findings. The existing migration boundary is unchanged.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Classified SQLite virtual and shadow tables before PostgreSQL content import, preserved ordinary lookalikes and external FTS content, and ensured temporary database fixtures are released after failed imports. The complete migration suites pass on both supported Python versions.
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
