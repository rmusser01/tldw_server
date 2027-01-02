---
id: TASK-17902
title: Tell missing ChaChaNotes tables from missing runtime grants
status: Done
labels:
- postgres
- docs
- db
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On PostgreSQL, ChaChaNotes told an operator that tables were missing when a separate runtime role simply had no privilege on them, because information_schema.tables hides such tables. This affected ingestion_sink_receipts, db_schema_version, the note_semantic tables and the document generator tables, and sent the operator the wrong way. The runtime grant list in the PostgreSQL migration guide also stopped at schema 98 and omitted tables the startup check now reads. ChaChaNotes must keep refusing to open in every case.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A runtime role with no access to an existing ingestion_sink_receipts is refused with a message naming the missing grant
- [x] #2 A runtime role facing an absent ingestion_sink_receipts is still told to initialize ChaCha as its schema owner
- [x] #3 The guide's runtime grants, applied as written to an ordinary role, let startup pass, and the published copy matches
- [x] #4 Shared table_exists behaviour is unchanged for other callers
- [x] #5 The same distinction holds for db_schema_version, the note_semantic tables and the document generator tables. A mix of hidden and absent note_semantic tables names only the hidden ones; the document generator refusal always names all four of its tables
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This corrects error messages and an operator guide; authority rules are unchanged. The required grants were measured by opening ChaChaNotes as a role with none and adding each one PostgreSQL asked for.
Verified on a private PostgreSQL 18 cluster with a login role that owns nothing. Each new message test failed before its fix. 36 ordinary-role tests and 163 receipt, document schema, structure, lock and bootstrap tests pass. Of 133 migration and split tests, 8 fail, with the same errors on unmodified dev f37b41d9e44. Bandit on the changed app files: 0 findings before and after. Two Opus reviews: no critical findings; all findings fixed.
Not run: the full suite. Also failing on unmodified dev: test_current_product_schema_reopens_with_additive_receipts[notes] (SQLite), three published-docs drift tests, and the tenancy test that PR #5997 repairs, which passes on this code with that repair.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
When a separate PostgreSQL role cannot use ingestion_sink_receipts, db_schema_version, the note_semantic tables or the document generator tables, ChaChaNotes now names the grant to run instead of reporting them missing or damaged. Absent tables keep their messages, and every case still refuses. table_exists is unchanged. The migration guide lists every grant needed to open ChaChaNotes plus the writer grants, and tests run both lists as printed.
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
