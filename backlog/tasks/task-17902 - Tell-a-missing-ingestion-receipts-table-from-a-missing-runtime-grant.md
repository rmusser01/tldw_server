---
id: TASK-17902
title: Tell a missing ingestion receipts table from a missing runtime grant
status: Done
labels:
- postgres
- docs
- db
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On PostgreSQL, ChaChaNotes startup reports 'Ingestion sink receipts table is missing; initialize ChaCha as its schema owner' when the table exists but the separate runtime role has no privilege on it, because information_schema.tables hides such tables. The operator is sent the wrong way. The runtime grant list in the PostgreSQL migration guide also stops at schema 98 and omits relations the startup check now reads. Startup must keep refusing in both cases.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A runtime role with no access to an existing ingestion_sink_receipts is refused with a message naming the missing grant
- [x] #2 A runtime role facing an absent ingestion_sink_receipts is still told to initialize ChaCha as its schema owner
- [x] #3 The guide's runtime grants, applied as written to an ordinary role, let startup pass, and the published copy matches
- [x] #4 Shared table_exists behaviour is unchanged for other callers
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This corrects an error message and an operator guide; authority rules are unchanged. The required grants were measured by starting ChaChaNotes as a role with none and adding each one PostgreSQL asked for.
Verified on a private PostgreSQL 18 cluster with a role that owns nothing. Before: a hidden receipts table was reported as missing, and the guide's grants alone did not let ChaChaNotes open. After: the 4 new role tests, 14 receipt unit tests and 30 ChaCha-related runtime tests pass. Opus review: no critical findings; all findings fixed. Bandit on the changed app file: 0 findings before and after.
Not run: the full suite. Failing on unmodified dev as well: test_current_product_schema_reopens_with_additive_receipts[notes] (SQLite), three published-docs drift tests, and the tenancy test that PR #5997 repairs. Left as follow-ups: a hidden db_schema_version and hidden note_semantic_* tables still get misleading messages.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
ChaChaNotes now looks a hidden ingestion_sink_receipts up in the PostgreSQL catalog and names the missing grant; an absent table still asks for the schema owner, and both cases still refuse. table_exists is unchanged. The migration guide lists every grant needed to open ChaChaNotes plus the writer grants, and tests run both lists as printed.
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
