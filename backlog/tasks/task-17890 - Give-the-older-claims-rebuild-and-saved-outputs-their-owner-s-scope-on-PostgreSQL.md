---
id: TASK-17890
title: Give the older claims rebuild and saved outputs their owner's scope on PostgreSQL
status: In Progress
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during the Phase 17 review. These paths open the media database without the owner's scope, so PostgreSQL row security hides or refuses their rows. They fail the same way on dev, before the Phase 4 child-table policies. (1) ClaimsRebuildService runs rebuild_claims_for_media in a plain thread, so every media item looks missing and the rebuild is skipped. (2) outputs_service saves an output as media through run_in_executor without copying the request context. (3) hard_delete_email_tenant_data and enforce_email_retention_policy(hard_delete=True) cannot remove email media that is already soft-deleted; no app caller was found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A claims rebuild submitted by a user replaces that user's claims under a role that cannot bypass row security
- [ ] #2 Saving an output as media works under the same restricted role
- [ ] #3 Email tenant deletion removes soft-deleted media, or the unused functions are removed
- [x] #4 A claims rebuild whose notification write fails on PostgreSQL either keeps the new claims or reports a failure
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Also check these paths, which the review found without the owner's scope on PostgreSQL (not confirmed by a test): paper_search.py ingest (run_in_executor without copy_context, then a Media insert), live audio transcript saving in audio_streaming.py, connectors_worker.py.
Older gaps to repair here: (a) databases upgraded past media schema v23 by a restricted owner before TASK-17975 can have next_transcription_run_id below MAX(transcription_run_id)+1, so the next transcript fails on the unique index; (b) persist_claims_if_applicable deletes the old claims before saving the new ones, so a failed re-save loses the old set (the item now shows a warning). One transaction needs review notifications to be sent after commit first.
(c) In rebuild_claims_for_media on PostgreSQL, a failed statement while store_claims records review notifications aborts the outer transaction, but store_claims still returns the count and the rebuild reports "ok" although nothing changed (the old claims survive).
Status 2026-12-26: criterion 1 is done here. Criterion 4, with gaps (b) and (c), is covered by TASK-18265 (PR 6071) and TASK-18266 (PR 6073). Criteria 2 and 3, the other unconfirmed paths and gap (a) are still open.
Criterion 1: the rebuild service, the Claims job and the scheduled scan ran without a content scope. They now use claims_rebuild_scope, which acts as the task's owner and never as an admin. The scheduled tasks already carried their owner, but the scan that selects them had no scope and found nothing. An admin's rebuild-all on PostgreSQL listed every account's media and queued all of it for one owner; it now lists that owner's media only. SQLite gets no scope: one would hide claims on media saved under a worker's client ID, such as mediawiki_import, and lose their review notifications.
Limits: a rebuild sees its owner's personal media, not team or organization media (no app path sets that visibility today). A media item the owner cannot see is still skipped as media_missing and counted as processed. An admin who rebuilds one item of another account must pass user_id, or it is skipped this way.
ADR check: ADR required: no. This restores the intended behaviour with the owner scope the other background workers already use; it sets no new rule.
Verification of criterion 1 (Python 3.12, private PostgreSQL 18 in UTC, role without BYPASSRLS): the new PostgreSQL tests failed before the fix and pass after it, and the SQLite guards pass on both. Live PostgreSQL server without any wrapper: user, Jobs and scheduled rebuilds all replace or create claims; the same probe passes on SQLite. For the Jobs check the worker ran as its own process, because the server ignores CLAIMS_JOBS_WORKER_ENABLED from the environment.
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
