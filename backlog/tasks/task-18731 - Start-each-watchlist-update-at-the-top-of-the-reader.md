---
id: TASK-18731
title: Start each watchlist update at the top of the reader
status: Done
labels:
- watchlists
- frontend
- bug
references:
- apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsReaderPane.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A user reported that after scrolling down in one watchlist update and opening another, the new update opens at the old scroll position. The reader pane (desktop) and the slide-over drawer (narrow screens) keep the same scrolling element when the selected item changes, and nothing resets its position.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Selecting another update in the desktop reader pane shows it from the top
- [x] #2 Prev/Next in the narrow-screen reader drawer shows the new update from the top
- [x] #3 Changing the state of the open update, such as marking it read, keeps the reading position
- [x] #4 Regression tests cover all three behaviours
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (local scroll-position fix, no architectural decision). Root cause: the desktop reader section and the drawer body are the scrolling elements and React keeps them mounted when the selected item changes, so scrollTop carried over (since 4a67c7af854). ItemsReaderPane now resets its scrolling parent in a layout effect keyed on articleItem.id, which covers clicks, j/k, Prev/Next, page jumps and advance-after-delete in both readers. A key on the article does not work: Chromium keeps the parent's scrollTop. Removed the unused readerPaneRef from ItemsTab. No documentation change needed.
Verification: the two reset tests failed before the fix (800 instead of 0); ItemsTab.reading-layout.test.tsx 17/17 after it. Chromium run of the real ItemsTab with stubbed data and the project Tailwind CSS, starting at 1500: opening another update stayed at 1500 before and went to 0 after, both by desktop click and by drawer Next; j also reset, and marking as read kept its position. ESLint 0 errors on the changed files, check-shared-hooks.mjs 0 failures, strict tsc and strict TS ratchet passed. Bandit not applicable (no Python). Not checked in the full app against a live server.
Known failures already on this branch, identical with and without this change: watchlists-translations-contract.test.ts (18: 84 untranslated keys, 1 missing English key items.cleanup.scopeMatching) and ItemsTab.chat-handoff.test.tsx (2, Chat about selected). ItemsTab.accessibility-baseline.test.tsx also hit its 15 s timeouts on a heavily loaded machine, with and without the change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Each watchlist update now opens at the top of the reader, on desktop and in the narrow-screen drawer, while changing the state of the open update keeps the reading position.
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
