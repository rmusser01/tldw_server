---
id: TASK-16176
title: Fold Unicode reading highlight searches on PostgreSQL C collations
status: To Do
labels:
- backend-audit
- media-and-retrieval
references:
- TASK-15721.3275
- TASK-15721.3276
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev 3f285a9087, tldw_Server_API/app/core/DB_Management/Collections_DB.py:5697–5715 lowercases the query in Python and lowers stored quote plus note with PostgreSQL LOWER. A native PostgreSQL 16.16 database using C collation returned Étude from LOWER of ÉTUDE, and STRPOS did not find the lowercase accented query. The actual test_collections_postgres_round_trip returned zero results for a saved matching highlight. SQLite uses tldw_unicode_lower for the same search. Apply consistent Unicode lowering while preserving the owner's filters, literal substring characters, and bounded result pagination. The visible effect is missed results for saved highlights with uppercase accented text.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Run the native PostgreSQL reading-highlight round trip on a C-collated database using an accented quote, a lowercase query, and literal percent/underscore characters. It returns the correct owner’s highlight, preserves the color filter, and excludes other owners.
- [ ] #2 Verify the equivalent SQLite contract, empty results, and the existing count and page order with bounded storage work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found during native verification of merged reading highlight fixes in PR #3938. Both Python runtimes reproduced the failure and a direct read-only PostgreSQL collation control isolated the cause.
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
