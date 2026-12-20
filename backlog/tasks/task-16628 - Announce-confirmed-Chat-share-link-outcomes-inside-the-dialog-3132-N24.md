---
id: TASK-16628
title: Announce confirmed Chat share link outcomes inside the dialog (#3132 N24)
status: Done
labels:
- chat
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make copy and revoke results available without tracking visual status changes. Keep the live region inside the modal and clear it when closed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Announce successful creation with copy, manual copy and confirmed revocation only after completion, without link details.
- [x] #2 Cover failure, repeated copy and stale results across closure. Verify keyboard behavior in Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared live region within the dialog, with explicit clearing on close. Four initial integration checks failed before implementation. bunx vitest run --maxWorkers=2 Header.share-links Header.character-mode chat-share-links LiveAnnouncer NotesGraphWorkspace passed 168 tests across 17 files. Playwright Chromium at 390 px with the real Header and Ant Design dialog, mocked clipboard and share service verified keyboard creation, two copies, deferred confirmation, revoke, Escape and fresh region on reopen. Both English catalogs match. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and 11 tests, git diff --check passed. No Python changes for Bandit. Screen reader listening remains external.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Announce successful share link creation with copy, repeat copies and confirmed revocation without exposing link contents or replaying stale results.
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
