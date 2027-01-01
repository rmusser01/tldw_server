---
id: TASK-18770
title: Translate the Watchlists strings still shown in English in the other 17 languages
status: Done
labels:
- watchlists
- frontend
- i18n
- tests
references:
- apps/packages/ui/src/assets/locale
- apps/packages/ui/src/components/Option/Watchlists/__tests__/watchlists-translations-contract.test.ts
- TASK-18750
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
About 490 Watchlists strings exist in each of the 17 non-English locale files but hold the English text, so people using those languages see pages in mixed languages. The contract test checks only that each key exists and has the right placeholders, so it does not notice. The same strings are untranslated on origin/dev. Follow-up to TASK-18750.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every Watchlists string that should be translated has a real translation in each of the 17 locales, with the same placeholders
- [x] #2 Strings that stay the same as English (names, addresses, code samples) are in a short explicit list in the contract test
- [x] #3 The contract test fails when a string is left in English
- [x] #4 The extension mirror files carry the same text for these strings
- [x] #5 The translations have had an independent review and its findings are fixed
- [x] #6 The other Watchlists tests and the tests that read locale files are no worse than before
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (translations and a test, no architectural decision).
Translations: 488 strings were English in all 17 locales. healthBar.runsOk was English in 11 of them, and items.shortcuts.readerHintStrip held an outdated English sentence in all 17. All are translated, with few/many (Russian, Ukrainian) and zero/two/few/many (Arabic) forms for the two plural families among them. Only strings that were English changed, apart from that one sentence. Words that are the same in a language, such as Regex or Audio, stay.
Queue wording: each string follows its own English text (briefing queue or report queue) in the way the locale file already names that queue.
English: alerts.ruleGuidance.regexPlaceholder showed two backslashes, which is not a working pattern; it now shows one, as the code default does. No other English text changed.
Contract test: a phrase of three or more words identical to English fails in any language, and a shorter label fails when it is identical in more than half of the languages. 25 names, addresses, code samples and technical terms are listed as allowed, and each entry is needed. Before the translations the new checks failed in all 17 languages.
Mirrors: the 21 files under src/public/_locales carry the same text for these strings. About 110 other keys per file are still missing there, as before; the extension build regenerates these files.
Verification: Watchlists 174 files, 1494 tests, all pass. The other 84 test files that read locale files, 1343 tests, all pass. Both ran with a 60 s limit per test because the machine was heavily loaded; the baseline run with the normal 15 s limit had 7 failures outside the new checks, none of them in translation tests. ESLint, the duplicate-key script and the locale-coverage script pass. check-i18n-glossary.js cannot run: its i18n-glossary.json is not in the repository. Bandit not applicable (no Python).
Review: nine independent Opus reviews read every string; 112 corrections, 13 of them real errors, all applied, plus 24 by the author where a finding in one language also applied to others. No native speaker has checked the text and it was not viewed in the running app.
Known and not changed: two faults in the English text, and so in every language. templates.visual.generateDisabledHint says the section is generated with AI, but POST /watchlists/templates/compose/section only lists the items of the run, and the default text in the code says so. tabs.sourcesTooltip is used for both the Feeds tab and the Setup & Health tab, so the second shows the tooltip of the first. Old translations also mix terms for the same thing in several languages (for example two words for briefing in Russian and Ukrainian).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Every Watchlists string that was still English is translated in the 17 other languages and in the extension mirrors, and the contract test now fails when a string is left in English.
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
