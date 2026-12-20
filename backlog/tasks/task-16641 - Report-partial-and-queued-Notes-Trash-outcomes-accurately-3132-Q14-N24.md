---
id: TASK-16641
title: Report partial and queued Notes Trash outcomes accurately (#3132 Q14 N24)
status: Done
labels:
- frontend
- notes
- api
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Expose queued Sync results alongside existing Trash counts and use translated, structured action feedback rather than raw response messages.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 TestClient verifies queued and immediate deletion status while preserving existing response fields.
- [x] #2 Announce a warning for skipped or failed deletions and avoid success for unconfirmed results. Communicate delayed sync without exposing raw response text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Exposes existing queued Sync results under ADR-142 with additive fields in the ADR-069 contract. Three red TestClient and ten red UI regressions plus malformed-flag regression. Python 3.12 with FastAPI 0.165.2 matched the original fingerprint before changes. Regenerated OpenAPI types and fingerprint and verified make openapi-drift-check. python -m pytest -q tldw_Server_API/tests/unit/test_notes_trash_purge_api.py tldw_Server_API/tests/Sync/test_sync_v2_notes_trash_purge.py passed 65 tests. python Helper_Scripts/ci/run_local_ci.py --fast passed including 117 static and 39 changed tests and production Bandit. Standalone Bandit including tests returned only B101 on 85 pytest assertions, five new. bunx vitest run --maxWorkers=2 NotesManagerPage.nl15.trash-polish NotesManagerPage.nl05.bulk NotesManagerPage.stage8.trash-restore NotesManagerPage.stage32.delete-undo NotesManagerPage.stage33.link-aware-delete-warning NotesTrashSearch NotesManagerPage.stage16.bulk-add-tags NotesManagerPage.ax03.keyboard-flow NotesManagerPage.ax05.offcanvas-list NotesManagerPage.stage21.accessibility-modal-focus chat-notes-color-classes.guard server-error-message.test passed 208 tests in 12 files. Shared lint, strict and scoped TypeScript, strict ratchet, copy lint and 11 tests and 14 English catalog comparisons passed. Playwright Chrome with simulated outcomes and the real Ant messages, English formatters and LiveAnnouncer passed 12 checks at 320, 390 and 1280px. No live user deletions or manual screen reader listening.
PR #5893 integration with dev 5c79c5e4dd. The only Git conflict with dev was the OpenAPI fingerprint. Verified the untouched PR contract, regenerated the fingerprint and paths from the combined Notes and setup sources with Python 3.12 and FastAPI 0.165.2, and passed make openapi-drift-check for both artifacts. The path list did not change. No new ADR is needed for regeneration under ADR-069. Proposed ADR-335 still covers the frontend CSS guard. Bandit reported only test assertions, with no production findings. The merged Backlog ID check passed.
The dev branch advanced to fdd7a3a70b during verification. The only overlap with the 60 new files was again the generated fingerprint. The final integration uses this newer base and regenerates from the combined sources including the visual novel schema changes. No Notes API source change was needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Report partial and unconfirmed permanent deletions as warnings. Announce deleted, skipped, failed and pending Sync counts without raw server messages. Older servers get a general sync hint.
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
