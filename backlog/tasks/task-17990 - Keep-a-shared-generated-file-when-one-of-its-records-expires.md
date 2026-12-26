---
id: TASK-17990
title: Keep a shared generated file when one of its records expires
status: Done
created_date: 2026-12-26 00:49
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the live check of PR 6035 under the restricted PostgreSQL role. cleanup_expired_files hard-deletes an expired registration and then unlinks its path without checking whether another registration of the same owner still uses that file. An active file, or one that can still be restored from trash, loses its bytes for good. The code is the same on dev. Permanent deletion and the trash purge already use StorageQuotaService.purge_generated_files, which holds the owner lock and keeps shared bytes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An expired record that shares its file with an active or restorable record is removed and the file stays
- [x] #2 A file whose expiry was extended or that was moved to trash after the scan is left alone
- [x] #3 An unshared expired file is still removed and usage is corrected once, on SQLite and PostgreSQL
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Route expiry through purge_generated_files and recheck the expiry under its lock. No ADR needed: it reuses the existing deletion path.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Expiry now uses the same locked removal as the trash, so shared bytes stay while another record uses them, and a file changed after the scan is skipped. Tests cover SQLite and PostgreSQL. Live check under the restricted role: 7 of 7.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
An expired generated file is removed only when nothing else uses its bytes.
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
