---
id: TASK-15896
title: Translate the whole Watchlists page into every shipped language
status: Done
labels:
- i18n
- watchlists
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
About 1,600 Watchlists strings existed only in English: keys never translated, keys used in code but missing from the English locale, and counts built by appending an English 's'. Translate the page completely into the 17 shipped languages and make counts use real plural forms.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every English Watchlists key has a translation in all 17 languages, in the web locale and the extension mirror
- [ ] #2 Counts use i18next plural forms instead of a {{plural}} suffix or English singular/plural words
- [ ] #3 Every literal watchlists: key the page uses exists in the English locale
- [ ] #4 A contract test enforces all three
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: no new ADR; copy and i18n wiring only.
- Translated 1,273 untranslated keys, then 308 keys that were used in code but missing from English (taken from the inline defaults), into ar, da, de, es, fa, fr, it, ja-JP, ko, ml, no, pt-BR, ru, sv, uk, zh, zh-TW. Each batch was validated for placeholders, plural forms per CLDR (ar zero-many, ru/uk few/many), script, and stray braces.
- Replaced about 25 '{{plural}}' / singular-plural label sites with count plurals (_one/_other), including the bulk-delete summary (nested counted monitors phrase), group and tag counts, the report builder counts (which were hard-coded English) and the monitor scope summary. Removed two unused onboarding keys.
- Split sources.emptyTableDescription into filtered and unfiltered keys, because one key served two default strings.
- The runtime ICU wrapper (i18n/icu-format.ts) resolves _one/_other through Intl.PluralRules. No translated string has an apostrophe directly before a brace, which ICU would treat as a quote.
- Tests: shared watchlistsT helper renders English plural forms from the locale in component tests. The translation contract now requires every English key in every language and English copy for every literal key in the Watchlists code.
- Known: tsc reports three type errors in Watchlists tests this change does not touch (WatchlistsPlaygroundPage.first-class, pipeline-wizard-sources, run-notifications), already present on dev.
- A live walk of every tab in de, ru, ar, ja-JP, fr and zh (populated Watchlist) found English relative times and Enabled/Disabled. The relative-time keys lived only in common, but the page's t is bound to the watchlists namespace, so dateFormatters now prefixes them with common:. The long forms (minutesAgo and the rest, as plurals), enabled, disabled, back, clear, yes, no and pagination.itemsPerPage were missing from common in every language, English included; they are added and translated. JobsTab now uses common:loading.title, because common:loading is an object. After the fix the walk found no Watchlists English in those languages.
- Verified: web Watchlists e2e 8 passed; extension Watchlists e2e 14 passed; Watchlists + locale + common-locale Vitest 1,738 passed; Watchlists PostgreSQL suite 861 passed (on #3956's branch, same Watchlists code).
- Out of scope, left as is: the tutorials namespace exists only in English (the 'New to this page?' tour card), and common is missing about 344 keys in other languages (e.g. the header 'Search commands').
Renumbered from TASK-15888 on 2026-11-30: dev took that ID for the Web Clipper upgrade repair while this PR was open.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
