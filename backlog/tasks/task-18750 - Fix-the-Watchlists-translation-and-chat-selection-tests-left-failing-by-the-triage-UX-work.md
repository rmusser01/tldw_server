---
id: TASK-18750
title: Fix the Watchlists translation and chat selection tests left failing by the
  triage UX work
status: Done
labels:
- watchlists
- frontend
- i18n
- tests
references:
- apps/packages/ui/src/assets/locale
- apps/packages/ui/src/components/Option/Watchlists/__tests__/ItemsTab.chat-handoff.test.tsx
- https://github.com/rmusser01/tldw_server/pull/6099
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-18573 added about 84 English Watchlists strings without translating them, used items.cleanup.scopeMatching without English copy, and replaced the always-present bulk tools with a selection bar that appears only when updates are checked. 18 tests in watchlists-translations-contract.test.ts and 2 in ItemsTab.chat-handoff.test.tsx fail as a result, and people using the other 17 languages see English text for the new controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 English has copy for every Watchlists key the page uses, including items.cleanup.scopeMatching
- [x] #2 Each of the 17 other locales has a real translation for every English Watchlists string, with the same placeholders
- [x] #3 The extension mirror files carry the same new strings as the main locale files
- [x] #4 The two chat selection tests check the selection bar as the TASK-18573 design describes it, without weaker coverage
- [x] #5 The other Watchlists tests are no worse than before
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (translations and test updates, no architectural decision).
Translations: 85 strings added to each of the 17 locales and to the 20 non-English extension mirror files (the English files gained items.cleanup.scopeMatching). No existing string changed. These keys have no plural forms, so where the noun changes with the number the text uses a 'Label: {{count}}' form that is right for any count. The queue for a briefing is named as the item badge on the same page names it.
Mirrors: the tests that compare src/public/_locales with src/assets/locale cover only the setup, latest briefing, accessibility and output error sections, and the extension build regenerates the mirrors. The mirrors were already 495 keys behind on origin/dev; that gap is unchanged.
Chat tests: the tests were out of date, not the component. Section 5.4 of the TASK-18573 design shows the selection bar only while updates are checked (or batch progress shows), with the count in the bar and a button named Chat. The first test now also clicks Chat and checks that both checked updates are handed over; the second checks that the button appears and disappears with the selection; the disabled button with nothing selected is now checked in ItemsTab.batch-controls.test.tsx. Each check was seen to fail against a deliberately broken ItemsBulkBar.
Verification: before, 174 Watchlists test files, 1473 tests, 20 failures. After, 174 files, 1473 tests, 0 failures. The other 83 UI test files that read locale files pass (1277 tests). ESLint passes on the changed test files, the duplicate-key and locale-coverage scripts pass. An earlier full run had one 15 s timeout in WatchlistSetupWizard.test.tsx on a heavily loaded machine; it passed in the final run and alone.
Review: two Opus reviews of the translations and tests, no critical findings, all findings fixed. No native speaker has checked the text and it was not viewed in the running app. Bandit not applicable (no Python).
Known and not changed: about 300 older Watchlists strings are still English in each of the 17 locales.
Renumbered from TASK-18747 before publishing: two parallel sessions had taken that id.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
All English Watchlists strings now exist in the 17 other languages and in the extension mirrors, the missing English string is added, and the two chat selection tests match the selection bar design. All 20 failures are gone.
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
