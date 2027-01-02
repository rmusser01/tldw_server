---
id: TASK-16662
title: Announce Chat Search and Context copy results (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The results and preview menus write to the clipboard without handling rejection or announcing the outcome.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both menus announce successful plain text and Markdown copies with the shared announcer.
- [x] #2 Rejected or unavailable clipboard writes announce localized recovery guidance without leaking technical details or rejecting the menu action.
- [x] #3 Keyboard focus returns to the copy trigger and retry succeeds.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This reuses the existing announced message wrapper and existing localized feedback for both menus. Both menu cases failed before implementation. bunx vitest run --maxWorkers=2 RagSearchBar.test useRagResultsDisplay MenuButton.test LiveAnnouncer.test useAntdMessage passed 26 tests across 5 files. Chromium exercised the results hook with MenuButton, LiveAnnouncer and Ant modal at 320, 390 and 1280px. Six cases covered denial or missing API, keyboard focus, formats and successful retry. Shared UI lint, strict TypeScript, strict ratchet, scoped TypeScript, copy lint and diff checks passed. Chromium used a simulated clipboard. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Announce successful copies politely and give assertive manual recovery guidance when clipboard writes fail in Chat search results or previews.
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
