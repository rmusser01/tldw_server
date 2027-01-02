---
id: TASK-17909
title: 'Remediate retro Important findings for Personalization, Guardian, Flashcards,
  Audio Studio, and Media (#5455 #5360 #5219 #5172 #5165 #5100 #4976)'
status: Done
labels:
- retro-remediation
- personalization
- media
- collections
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate 10 live Important code review findings across 7 retroactively reviewed Personalization, Guardian, Flashcards, Audio Studio, and Media PRs (#5455, #5360, #5219, #5172, #5165, #5100, #4976). ADR required: no — localized query tuning, input validation, error classification, and test isolation within existing architectures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 #5455: Reduce mock density and add DATABASE_URL/USER_DB_BASE_DIR isolation + reset_settings() in test_media_collection_ordinals.py.
- [x] #2 #5360: Replace O(N) WHERE user_id=? AND id IN (SELECT value FROM json_each(?)) with CROSS JOIN json_each(?) in Personalization_DB.py.
- [x] #3 #5219: Reject/normalize blank quiet_hours and allow clearing + HH:MM validation in PreferencesUpdate and personalization.py.
- [x] #4 #5172: Distinguish UNIQUE conflicts (409) from FK/CHECK/trigger IntegrityErrors (500) in Guardian_DB.create_relationship and create_relationship_draft.
- [x] #5 #5165: Catch encrypted, unsupported-compression, corrupted LZMA/BZIP2, truncated/Zip64, and non-UTF8 media manifest errors in _open_apkg_archive as HTTP 400.
- [x] #6 #5100: Hash normalized _settings instead of raw _object storage envelope in Audio Studio ready_export and add regression tests for migrated/metadata sections and project edits.
- [x] #7 #4976: Fix implicit auto_email delegation for legacy fields/boost_fields and harden email_query_ops.py against None/non-datetime date_range and unknown keys/sort_by.
- [x] #8 Targeted pytest, ruff/mypy ratchets, suppression guard, Bandit, and pre-push code review pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (2901be8e) addressed all 1 Critical + 3 Important + 4 Minor items: updated test_companion_context.py trace assertion for CROSS JOIN, routed _import_referenced_media through _read_zip_info_with_limit, narrowed Guardian_DB._is_unique_integrity_error to SQLITE_CONSTRAINT_UNIQUE, validated ISO-8601 date_range strings with Mapping annotations in email_query_ops, reused project settings in ready_export, cleaned up _synchronized_competing_writers teardown, and expanded regression tests. Expanded verification: 229 passed, 16 skipped (PG), 0 failed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated all 10 Important findings across #5455, #5360, #5219, #5172, #5165, #5100, #4976. 86/86 pytest passed (5 ordinals, 21 apkg_importer, 7 apkg_atomicity, 20 ready_export_api, 18 ready_export_worker_api, 9 ready_export_worker, 6 retro_fixes), ruff/mypy ratchets 0 new, suppression guard passed, Bandit 0 changed-line hits.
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
