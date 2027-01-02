---
id: TASK-18772
title: Update the outdated Watchlists draft button, tab name and tour texts in all
  languages
status: Done
labels:
- watchlists
- frontend
- i18n
- tests
references:
- apps/packages/ui/src/tutorials/definitions/watchlists.ts
- apps/packages/ui/src/components/Option/Watchlists/TemplatesTab/VisualComposerPane.tsx
- apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx
- TASK-18771
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Several Watchlists texts are older than the code, because the locale text replaces the default text in the code. The button and run picker of the visual template editor say generate instead of draft. The tour step on the Setup & Health tab is called Add Feeds and describes feeds only, its first step says sources instead of feeds, and its Reports step has no locale text, so it shows in English in every language. In the 17 other languages the Setup & Health tab is still called Feeds and monitors, and Collect in the phone menu. Found in TASK-18771.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The section button and run picker say draft instead of generate, in all 18 languages
- [x] #2 The Setup & Health tab has the same name in the tab bar, the phone menu and the tour, in all 18 languages
- [x] #3 Every step of the Watchlists tour has text in all 18 languages and matches the English text written in the code
- [x] #4 Tests fail on the old texts and pass on the new ones
- [x] #5 The extension mirror files carry the same text
- [x] #6 The changed translations have had an independent review
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (texts, one tour step and tests). ADR-141 already sets the tab name and the flat tab bar.
Cause: the text in the locale file wins over the default text in the code. These texts had been changed only in the code, or were never added to the locale files.
Texts: the section button, run picker and error message of the visual template editor say draft. The Setup & Health tab has one name per language in the tab bar, the phone menu and the tour, and it differs from that language's Settings label. The first tour step says feeds, and the Reports step now has locale text.
Tour: the flat tab bar has a Feeds tab instead of Setup & Health, so one step cannot be right in both layouts. The default tab bar now shows a Setup & Health step (new keys setupHealthTitle and setupHealthContent, target watchlists-setup-health). The flat tab bar keeps the Add Feeds step with its old text. Both steps are optional, so the tour shows only the one that fits.
Tests: the English locale text must equal the code in the visual template editor and the tour, every language must have every tour text, and the tab name must be the same in all three places. On the old texts 36 tests failed. A page test checks the tour targets in both layouts. An outdated translation that is present and not English would not be noticed.
Review: one independent Opus review of the code and every language, and a second pass after the fixes. No wrong translation was found. Wording, test and tour findings were applied. No native speaker has checked the text and it was not viewed in the running app.
Known and not changed: in the flat tab bar the Reports step still mentions templates, which have their own tab there. A tour started before the tabs have loaded skips the Setup & Health or Add Feeds step. The Help window and the chat guide list count both optional steps (5 steps, 4 shown), as they do for other tours with optional steps. POST /watchlists/templates/compose/section copies the prompt text itself into the section.
Verification: 266 test files (all 174 of Watchlists and 92 others that read locale or tour files) ran at a load of about 60 to 90. 16 of 2885 tests failed: 14 at time limits, one speed test and one button that was not ready in time. All 95 tests of those seven files pass on a rerun. The page test for both layouts, changed during that run, and the tour runner tests pass on the final state (38 tests). A comparison with the previous commit shows that only the intended keys changed in the 36 locale files and 42 mirrors, and that the mirrors match. ESLint, the duplicate-key script and the locale-coverage script pass. Bandit not applicable (no Python).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
