---
id: TASK-16630
title: Identify Chat share links by label in the dialog and action names (#3132 N24)
status: Done
labels:
- chat
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the existing list response label to make repeated Copy and Revoke actions distinguishable. Retain the submitted label when refresh fails after creation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show trimmed labels and a short identifier, handle blank or duplicate labels and disambiguate matching prefixes.
- [x] #2 Keyboard actions identify the right link without using its URL or token and keep the shared announcements.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing optional label field from ConversationShareLinkListItem. Two initial integration tests failed on missing names. bunx vitest run --maxWorkers=2 Header.share-links Header.character-mode chat-share-links LiveAnnouncer ChatHeader chat-notes-color-classes.guard antd-theme.accessibility TldwApiClient.share passed 268 tests across 8 files. Chromium Playwright with mocked share requests and clipboard at 320, 390, 768 and 1280 px verified duplicate labels and ID prefixes, blank and 80-character labels, keyboard copy of the second and revoke of the first, and no horizontal overflow. Shared lint, strict and scoped TypeScript, strict ratchet, copy lint and 11 tests and git diff --check passed. No Python changes for Bandit. Listening with VoiceOver and NVDA remains external.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Display the submitted label with a short share ID, expand matching prefixes, and include the same context in Copy and Revoke button names. Preserve the label after creation if refresh fails.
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
