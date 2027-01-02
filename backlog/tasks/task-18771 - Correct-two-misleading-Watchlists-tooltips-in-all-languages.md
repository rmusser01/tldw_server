---
id: TASK-18771
title: Correct two misleading Watchlists tooltips in all languages
status: Done
labels:
- watchlists
- frontend
- i18n
- tests
references:
- apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx
- apps/packages/ui/src/components/Option/Watchlists/__tests__/watchlists-translations-contract.test.ts
- TASK-18770
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two Watchlists tooltips say something untrue, in every language. In the visual template editor the hint on the disabled Generate section button says the section is generated with AI, but POST /watchlists/templates/compose/section only lists the items of the run. The Setup & Health tab shows the tooltip of the Feeds tab, because both use the key tabs.sourcesTooltip and the locale text replaces the default text in the code. Found in TASK-18770.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Generate section hint no longer mentions AI, in English and the 17 other languages
- [x] #2 The Setup & Health tab has its own tooltip that names feeds, monitors and run activity, in English and the 17 other languages
- [x] #3 A test fails when the English text of a Watchlists tooltip differs from the text written beside its key in the code
- [x] #4 The extension mirror files carry the same text
- [x] #5 The changed translations have had an independent review
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (two texts, one new translation key and a test).
Cause: the text in the locale file wins over the default text in the code. The hint had been corrected only in the code, and the Setup & Health tab reused the key of the Feeds tab. The hint now has the text from the code, and the Setup & Health tab has its own key, tabs.setupHealthTooltip.
Test: for each tooltip with a literal title, the English locale text must equal the text written in the code. Before the fix it reported exactly these two of 38. Tooltips with conditional or variable titles are not covered.
Mirrors: a comparison with the previous commit shows that only these two strings changed in the 18 locale files and 21 mirrors, and that the mirrors match.
Review: one independent Opus review of the code and every language. It found no wrong translation; nine wording suggestions and two remarks about the test were applied. No native speaker has checked the text and it was not viewed in the running app.
Verification: Watchlists (174 files) and the 83 other test files that read locale files ran at a load of 50 to 90. 13 of 2772 tests failed: 11 at time limits written in the test files, one speed test and one button that was not ready in time. All 13 pass when their files run with one worker each. The translation test, the two page tests, the composer test and 16 locale test files pass on the final wording. ESLint, the duplicate-key script and the locale-coverage script pass. Bandit not applicable (no Python).
Known and not changed: templates.visual.generateSection and templates.visual.selectRunPlaceholder still show older wording than the code (generate instead of draft). The tutorial step on the Setup & Health tab still describes feeds only (tutorials watchlists.basics.feedsTitle and feedsContent). subViews.collect reads Feeds and monitors in the 17 other languages. POST /watchlists/templates/compose/section copies the prompt text itself into the section.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Generate section hint no longer claims AI, and the Setup & Health tab has its own tooltip, in all 18 languages and the extension mirrors. A test now fails when a tooltip shows a different English text than the code intends.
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
