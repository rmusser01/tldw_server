---
id: TASK-17996
title: Remove the original file when media is permanently deleted
status: To Do
created_date: 2026-12-26 01:30
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the live check of PR 6035; the same on dev. DELETE /media/{id}/permanent removes the database rows but leaves the uploaded original on disk. The orphan cleanup that would remove it later (services/media_files_cleanup_service.py) has no caller: start_cleanup_scheduler is never started, so MEDIA_FILES_CLEANUP_ENABLED=true has no effect.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Permanently deleted media leaves no original file behind, or the cleanup removes it after the grace period
- [ ] #2 MEDIA_FILES_CLEANUP_ENABLED starts the cleanup, and a test covers the startup wiring
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
When the database cannot be reached, cleanup_orphaned_files raises PoolTimeout instead of reporting 'degraded' (nothing is deleted). Catch it before a scheduler starts the loop, or the loop ends for good.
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
