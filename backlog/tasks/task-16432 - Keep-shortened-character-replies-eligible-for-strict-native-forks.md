---
id: TASK-16432
title: Keep shortened character replies eligible for strict native forks
status: Done
labels:
- chat
- persona-visuals
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up TASK-16415. A content edit can strand UTF-16 emote offsets beyond the end of the saved answer and block a subsequent strict fork.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A shortened reply forks with the edited text and no invalid expression metadata.
- [x] #2 Preserve usable emotes and unrelated metadata. Malformed inputs and non-assistant emotes remain rejected.
- [x] #3 Exercise the edit and native fork paths with regression tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/049-chat-history-selection-ownership.md and Docs/ADR/050-native-chat-fork-storage-lifecycle.md govern. This repairs stale presentation metadata within existing owner and snapshot boundaries.
Reproduced the strict capture 409 and rejected client recapture. Review caught a valid prefix being discarded. The edit now trims only cues past the new UTF-16 end inside the original owner lock and versioned transaction. Recapture verifies the exact surviving cues, final mood and all unrelated content. Re-review found no remaining issues. No backfill or relaxation of strict validation for already-invalid rows.
Verified on dev 22dfbd96c3. 158 server tests passed including SQLite, PostgreSQL, rollback, strict fork and second fork. 447 tests passed in each of shared UI, web and extension. Full frontend typecheck, Ruff, changed-line Black, compilation and diff checks passed. ESLint reported one existing test warning and zero errors. Bandit found 200 test assertions only and no scan errors. The repository-wide pytest run was interrupted during collection after seven minutes on the earlier base.
PR #5066 review follow-up. Qodo reported exhausted credits. Independent review requested explicit coverage of older servers that leave metadata untouched after saving text.
The requester waived the human-written Change summary for PR #5066 only. Older servers may save text without trimming cues. Recapture still requires exact equality when metadata revisions are unchanged, and fixing strict forks requires the server update. Added a compatibility regression and verified 448 tests in each of shared UI, WebUI and extension. Full frontend typecheck passed. No new lint or production Bandit findings.
Renumbered after PR #5060 landed on dev with the same task number. Both original patches replayed unchanged. Regression check for duplicate task IDs reproduced before this correction.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Saved assistant replies remain eligible for strict forks after shortening. The edit keeps in-range emotes, restores the last remaining mood and removes both fields when no cue fits. Save accepts only the corresponding metadata change.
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
