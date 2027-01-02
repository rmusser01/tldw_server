---
id: TASK-17899
title: 'Remediate retro Important findings for Sync v2 storage target, projection
  counts, and restore attachments (#4648, #4646, #4643)'
status: Done
labels:
- retro-review
- sync
- db
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Batch remediation of 8 live Important findings from retroactive Carbon code reviews of Sync v2 PRs #4648, #4646, and #4643. ADR required: no (targeted bugfixes within existing Sync v2 storage, projection, and restore contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Fix sync_storage_target.py and notes_deletion_home.py SQLite file: URI handling (#4648)
- [x] #2 Filter attachment_projection_counts to accepted envelopes with server_sequence > 0 (#4646)
- [x] #3 Fix restore_attachment_statuses, restore_candidate_ranges JSON/apply_status, parser init when initialize=False, and cross-query fence consistency (#4643)
- [x] #4 Regression tests and static/security gates pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Neon review fixes: extracted _append_restore_preview_attachments out of SyncV2Service.restore_preview (<=593 lines), added per-domain max_cursors CTE fencing to list_restore_object_heads (SQLite & PG) and passed latest_cursors from restore_preview, canonicalized SQLite file: URIs in SyncStorageTarget.database_config(), preserved #fragment and merged mixed-case duplicate query keys in sync_storage_target.py, added regression tests. Verified pytest, guard=0, ruff=0, TQT=None.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated 8 live Important retro findings across Sync v2 PRs #4648 (case-insensitive SQLite file: URI handling, query-param preservation, unquoting, anonymous shared-memory isolation, and notes_deletion_home URI path extraction), #4646 (attachment_projection_counts filter for status='accepted' AND server_sequence > 0), and #4643 (restore_attachment_statuses deleted_at IS NULL, completed-session null blob_id non-fallback, upload_id DESC tie-breaker, restore_candidate_ranges safe JSON validation & COALESCE apply_status, read-only parser resolution when initialize=False, and max_cursor bounding between restore_candidate_ranges and head queries). Verified with 33 targeted pytest tests, ruff, ruff/mypy ratchets, suppression guard, full Bandit -q (0 findings), and EOF check. ADR required: no.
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
