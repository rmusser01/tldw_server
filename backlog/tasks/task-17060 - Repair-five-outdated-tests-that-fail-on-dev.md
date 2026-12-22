---
id: TASK-17060
title: Repair five outdated tests that fail on dev
status: Done
labels:
- backend
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
test_video_review_job_fences_stale_or_cancelled_work[newer_review_during_lookup] fails on dev. It replaces get_persona_visual_pack_current_review on the ChaCha database, but the review job reads it from persona_state_store, so the newer review is never simulated.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test simulates a newer review landing during the lookup, and passes
- [x] #2 Removing the job's version check makes the test fail
- [x] #3 The simulated PostgreSQL store accepts the settings savepoint and the shortened-reply query, and its three tests pass
- [x] #4 The two-character pack test expects the shared backgrounds and opening CG, and passes
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The worker moved to db.persona_state_store in 1702f9c8f6b (TASK-16562); the test still replaced the method on the database. ADR required: no (test-only).
Scope widened with the requester's approval on 2026-12-22 to dev's other four failing tests, all outdated tests: settings saves run in a savepoint since d315edbb422; message edits query emote metadata since ade1c886548; v2 manifests list missing shared images since ea3860d8231 (Docs/Design/2026-12-17-vn-pack-cast.md). ADR required: no (test-only).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Five tests that failed on dev now match the app; no product code changed. The simulated-store and pack files were run in full: all 138 tests passed, with one unrelated cleanup error because the tokenizer download is blocked locally. With the version check, the row lock, the savepoint or the shared-image rows removed, the matching tests fail.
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
