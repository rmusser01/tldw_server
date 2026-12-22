---
id: TASK-17060
title: Repair the outdated stale-review test for persona video review jobs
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
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The worker moved to db.persona_state_store in 1702f9c8f6b (TASK-16562); the test still replaced the method on the database. ADR required: no (test-only).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The stale-review case replaces the lookup on persona_state_store, which the job calls. All three cases pass; with the job's version check disabled, the case fails.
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
