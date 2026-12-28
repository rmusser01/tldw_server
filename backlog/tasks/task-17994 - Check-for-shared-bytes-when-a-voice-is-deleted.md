---
id: TASK-17994
title: Check for shared bytes when a voice is deleted
status: To Do
created_date: 2026-12-26 01:12
priority: medium
updated_date: 2026-12-26 01:19
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while reviewing TASK-17990; the same on dev. Deleting a voice (TTS/voice_manager.py) and StorageQuotaService._unlink_voice_clone_file unlink a file without checking whether another registration uses it. purge_generated_files already does this check.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Deleting a voice keeps bytes another registration uses
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
voice_manager.py also permanently unregisters every matching Voice Studio record first, including those that match by file name alone, so deleting voice processed/a.wav drops the registration for voice_clones/a.wav. A check at the unlink alone does not fix that.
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
