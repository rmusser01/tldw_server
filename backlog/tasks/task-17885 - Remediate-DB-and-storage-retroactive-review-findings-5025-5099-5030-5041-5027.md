---
id: TASK-17885
title: 'Remediate DB and storage retroactive review findings (#5025, #5099, #5030,
  #5041, #5027)'
status: Done
labels:
- backend
- db
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate Important retroactive code review findings across DB Management and PrivilegeMaps: qualify advance_postgres_serial with table_schema instead of hardcoded public (#5025), parse ISO date_from/date_to strings to timezone-aware datetimes for PG TIMESTAMPTZ in PrivilegeMaps/snapshots.py (#5099), preserve primary exceptions in Connectors_DB._connector_write and unwrap db.acquire() before unbound_key check (#5030), fix SQLite json_extract unquoting/post-init message_metadata healing/cursor closing in chacha/message_store.py (#5041), and include soft-deleted legacy_backfill_worker rows during email legacy backfill repair & owner discovery (#5027). ADR required: no (bugfixes and DB-layer hardening inside existing DB_Management and PrivilegeMaps modules).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 advance_postgres_serial qualifies sequences with ident(table_schema) instead of hardcoded public
- [x] #2 PrivilegeMaps/snapshots.py parses ISO date_from/date_to strings safely for PostgreSQL TIMESTAMPTZ queries
- [x] #3 Connectors_DB._connector_write preserves primary exceptions during savepoint cleanup and execute_binding_upsert checks unbound_key cleanly
- [x] #4 chacha/message_store.py get_conversation_citations avoids SQLite json_extract string double-decoding, heals message_metadata post-init, and closes streaming cursors
- [x] #5 media_db/email_legacy_backfill.py includes soft-deleted legacy_backfill_worker rows during repair and owner discovery, and all targeted tests, ruff, mypy, suppression guard, and Bandit pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 29 passed (test_conversation_citations_backends.py + test_email_legacy_backfill_runner.py + test_privilege_snapshot_store.py) + 3 passed (test_postgres_sequences_and_connectors_write.py) = 32/32 passed; ruff diff-ratchet 9 files 0 findings; guard_python_suppressions_and_todos.py PASS; bandit 0 findings; mypy diff-ratchet 5 files 0 new findings.
Addressed pre-push review 44f9acf8: kept await db.commit() inside try in Connectors_DB._connector_write so commit failures trigger rollback cleanup; normalized date_from/date_to via _parse_datetime across both TIMESTAMPTZ and text modes (fixing ISO string AttributeError and SQLite Z vs +00:00 comparisons); bound _WORKER parameter in email_legacy_backfill._media_owners; guarded cursor.close() in chacha/message_store.py; expanded tests (real snapshot_pool roundtrip, ISO string/Z/invalid timestamp checks, commit-failure rollback and raw savepoint cleanup, cross-backend dropped-table heal, relative path resolve_legacy_email_target). Re-verified 35/35 pytest, ruff 0, mypy 0, guard PASS, bandit 0.
PR #6024 review fixes: replaced closure-captured lists with test-double attributes in test_postgres_sequences_and_connectors_write.py (clearing 3 tautology_suspect flags), normalized string generated_at timestamps to canonical UTC ISO in PrivilegeSnapshotStore._to_iso, and removed redundant local Path import in test_email_legacy_backfill_runner.py.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated retroactive Important findings across 5 merged DB/storage PRs (#5025, #5099, #5030, #5041, #5027) and addressed all pre-push review findings: table_schema interpolation in postgres_sequences.py; normalized UTC TIMESTAMPTZ/ISO timestamp filters in PrivilegeMaps/snapshots.py; primary-exception preservation and commit-failure rollback cleanup in Connectors_DB._connector_write plus acquire() dispatch ordering in execute_binding_upsert; JSON array type guards, redacted missing-table self-heal, and guarded cursor.close() finally cleanup in chacha/message_store.py; soft-deleted legacy_backfill_worker inclusion with bound parameter and path.resolve() canonicalization in media_db/email_legacy_backfill.py. Verified 35/35 pytest, ruff 0, mypy 0, guard PASS, bandit 0.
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
