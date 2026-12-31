---
id: TASK-17890
title: Give the older claims rebuild and saved outputs their owner's scope on PostgreSQL
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during the Phase 17 review. These paths open the media database without the owner's scope, so PostgreSQL row security hides or refuses their rows. They fail the same way on dev, before the Phase 4 child-table policies. (1) ClaimsRebuildService runs rebuild_claims_for_media in a plain thread, so every media item looks missing and the rebuild is skipped. (2) outputs_service saves an output as media through run_in_executor without copying the request context. (3) hard_delete_email_tenant_data and enforce_email_retention_policy(hard_delete=True) cannot remove email media that is already soft-deleted; no app caller was found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A claims rebuild submitted by a user replaces that user's claims under a role that cannot bypass row security
- [ ] #2 Saving an output as media works under the same restricted role
- [ ] #3 Email tenant deletion removes soft-deleted media, or the unused functions are removed
- [ ] #4 A claims rebuild whose notification write fails on PostgreSQL either keeps the new claims or reports a failure
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Also check these paths, which the review found without the owner's scope on PostgreSQL (not confirmed by a test): paper_search.py ingest (run_in_executor without copy_context, then a Media insert), live audio transcript saving in audio_streaming.py, connectors_worker.py.
Older gaps to repair here: (a) databases upgraded past media schema v23 by a restricted owner before TASK-17975 can have next_transcription_run_id below MAX(transcription_run_id)+1, so the next transcript fails on the unique index; (b) persist_claims_if_applicable deletes the old claims before saving the new ones, so a failed re-save loses the old set (the item now shows a warning). One transaction needs review notifications to be sent after commit first.
(c) In rebuild_claims_for_media on PostgreSQL, a failed statement while store_claims records review notifications aborts the outer transaction, but store_claims still returns the count and the rebuild reports "ok" although nothing changed (the old claims survive).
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
