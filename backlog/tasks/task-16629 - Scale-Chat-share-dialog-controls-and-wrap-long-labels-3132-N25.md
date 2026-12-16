---
id: TASK-16629
title: Scale Chat share dialog controls and wrap long labels (#3132 N25)
status: Done
labels:
- frontend
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Align share actions, fields and status text with the shared type and control scale and prevent clipping of long translations at narrow widths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared control heights, radii and type for form, link and recovery states.
- [x] #2 Check narrow, coarse pointer and desktop layouts with long labels and verify share interactions.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing control and caption tokens with scoped Ant Design sizing. The new layout assertion initially failed and long synthetic labels overflowed by 729 px at 320 px. bunx vitest run --maxWorkers=2 Header.share-links Header.character-mode chat-share-links LiveAnnouncer ChatHeader chat-notes-color-classes.guard antd-theme.accessibility passed 267 tests across 8 files. Chromium Playwright with shared Tailwind CSS, Ant Design, mocked share requests and clipboard at 320, 390, 768 and 1280 px passed keyboard create, copy, revoke and reopen with zero clipping or overflow under synthetic label expansion. Buttons measured 13 px type, 8 px radius, 28 or 32 px desktop height and 44 px on touch. Shared lint, strict and scoped TypeScript, strict ratchet, copy lint and 11 tests, git diff --check passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wrap share dialog content and actions, scale labels and recovery text, and increase touch targets while keeping status and link metadata compact.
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
