---
id: TASK-16176
title: Fold Unicode reading highlight searches on PostgreSQL C collations
status: In Progress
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
- [x] #1 Run the native PostgreSQL reading-highlight round trip on a C-collated database using an accented quote, a lowercase query, and literal percent/underscore characters. It returns the correct owner’s highlight, preserves the color filter, and excludes other owners.
- [x] #2 Verify the equivalent SQLite contract, empty results, and the existing count and page order with bounded storage work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found during native verification of merged reading highlight fixes in PR #3938. Both Python runtimes reproduced the failure and a direct read-only PostgreSQL collation control isolated the cause.
Rechecking against dev 30307d0790 on codex/audit-16176-unicode-highlight-search with isolated regression tests.
Temporary plan IMPLEMENTATION_PLAN_16176.md covers C-locale reproduction, Unicode-aware SQL and page regressions. ADR required: no. Reviewed Docs/ADR/README.md. Keep the existing per-owner read snapshot, schema and public search contract.
32 tests passed across the PostgreSQL Collections integration, Reading highlight pagination and reminders DB suites. The new case and the existing round trip both failed on the unmodified C-collated PostgreSQL 16.16 fixture and passed with the ICU selection. SQLite passed throughout. Scoped Ruff and Bandit passed and the 50 baseline mypy diagnostics were unchanged. This is a prerequisite for the notification storage draft. No API or deployment changes.
Published for review in https://github.com/rmusser01/tldw_server/pull/5426.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
PostgreSQL C casing left uppercase accented quotes out of reading results. Select the ICU root collation or a supported UTF-8 C collation inside the existing read snapshot and lower the joined quote and note before literal matching. Retain server-side counts, ordering, color and owner filters. If none of these collations are installed, PostgreSQL keeps its database default.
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
