---
id: TASK-17886
title: 'Remediate storage quota, generated files, and backup cache retroactive findings
  (#5026, #5007, #4995, #4994, #5005)'
status: Done
labels:
- bug
- storage
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate live retroactive Important findings from PRs #5026, #5007, #4995, #4994, and #5005. ADR required: no (bugfixes within existing storage/quota/cleanup boundaries).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Harden persistence.py original-file rollback/reconcile/cancel cleanup and storage_quota_service.py UserNotFoundError, floor clamping, and permanent-delete release (#5026)
- [x] #2 Fix purge_pending delay/starvation in generated_files_repo.py & storage_cleanup_service.py, add PG composite (user_id,id) index, and add purge_old_trashed_files tests (#5007)
- [x] #3 Use BaseException cleanup for staged files in Storage/generated_file_helpers.py and lock singleton initialization in get_storage_service() (#4995)
- [x] #4 Fix Windows extended-length path normalization in filesystem_storage.py/path_utils.py and harden _OriginalFileReader against unrecorded reads/seeks (#4994)
- [x] #5 Bound cold-cache offset scans and synchronize _backup_cache publication in admin_data_ops_service.py (#5005)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verified: 107/107 pytest (test_storage_quota_and_cleanup_retro_fixes.py + test_filesystem_storage.py + test_generated_file_helpers.py + test_generated_file_preflight.py + test_storage_cleanup_service.py + test_admin_backups_cache.py); ruff diff-ratchet 12 files 0 new findings; guard_python_suppressions_and_todos.py PASS; bandit 0 findings; mypy diff-ratchet 11 files 0 new findings.
Pre-push review 9c741924 fixes applied: resolve _with_native_usage before writing storage_cache, COALESCE(storage_used_mb, 0) null-safety, WeakKeyDictionary for loop locks, case-insensitive UNC extended-prefix normalization, deduplicated _publish_backup_window with cold-cache bounded scan + total caching + timestamp freshness tie-breaker, and expanded regression tests (154/154 pytest, ruff/mypy/guard/bandit 0).
Neon review fixes: extracted _register_or_rollback_original_file from add_media_orchestrate (777<=800 lines) with asyncio.shield + CancelScope Task.cancel() rollback protection (+test), replaced 2 globals in admin_data_ops_service.py with _BackupCacheState dataclass (0 globals) and eliminated redundant double full-tree scan on high-offset backup listing, extracted reconcile_media_originals_best_effort in storage_quota_service.py (0 endpoint get_storage_service() calls) + COALESCE/0.0 floor in SQL, rewrote permanent-delete/empty-trash test against real temp SQLite MediaDatabase (0 endpoint monkeypatches) and sorted imports. Verified 55 passed, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated live retroactive Important findings across 5 storage/quota/cleanup/backup PRs (#5026, #5007, #4995, #4994, #5005): hardened persistence.py original-file recovery (guarded get_media_files, shielded CancelledError blob delete, non-fatal reconcile_media_originals) and storage_quota_service.py (UserNotFoundError before cache write, retained_media_bytes floor clamp in update_usage, permanent media delete reconciliation); included purge_pending rows immediately with after_id cursor pagination to prevent poison-row starvation and added PG composite (user_id, id) index on generated_files; upgraded generated_file_helpers.py cleanup to BaseException and locked singleton publication in get_storage_service(); normalized Windows extended-length path prefixes in path_utils.py/filesystem_storage.py and hardened _OriginalFileReader against unrecorded reads/non-sequential seeks; bounded high-offset _backup_cache retention and guarded cache publication with monotonic invalidation generation. Verified 107/107 pytest, ruff 0, mypy 0, guard PASS, bandit 0.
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
