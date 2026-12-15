---
id: TASK-15897
title: Translate the shared app shell and page tours, and raise the redis-py floor
  to CI's 8.2
status: Done
labels:
- i18n
- frontend
- dependencies
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow-ups from TASK-15887 and TASK-15896. The common namespace was missing 344 strings in every shipped language, and the page-tour cards (tutorials namespace) existed only in English, so both showed English in all 17 languages. Separately, redis was unbounded (redis>=4.5.0); CI silently moved to redis-py 8.2, whose RESP3 handshake broke tests that dev had to repair in TASK-15887.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every language has every English common and tutorials string, with Arabic, Russian and Ukrainian plural forms
- [x] #2 Extension public mirrors exist for the new tutorials files, including the ja, zh_CN and zh_TW aliases
- [x] #3 redis-py's floor is the 8.2 release CI resolves, so local venvs and CI run the same major and protocol default
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Translations: 574 strings (344 common, 230 tutorials) per language, produced per language and gated by a checker for missing keys, {{placeholder}} parity, ICU plural syntax, the language's plural categories, and ICU apostrophe quoting. es, pt-BR and da also update chatSidebar.tabs.local from the stale 'Local' wording to match 'On this device'. Mirrors: sync-public-locales.js tutorials.json created 20 files (17 locales plus ja, zh_CN, zh_TW). Chat-sync review: conversations has FORCE ROW LEVEL SECURITY with USING and WITH CHECK on client_id, and the Sync materializer always passes the DB owner's client id, so no app-level predicate was added. Verification: 113 locale/tutorial Vitest files (1,933 tests) and 88 pyproject-reading pytest tests pass.
Redis: first capped below 9, then replaced at the owner's request with a floor of redis>=8.2.0. The cap did not stop the actual surprise (6.x locally against 8.2 in CI); the floor makes every install run 8.x with the RESP3 default CI tests against. No installed package constrains redis except unused extras (slowapi[redis], limits[redis]). The main .venv was upgraded from 6.4.0 to 8.2.0.
2026-12-03: after rebasing onto dev, translated the 19 Page Help glossary strings (#3731) into all 17 languages, matched the tour's Search & Context title to the glossary label in ar, fa, ml, uk and zh-TW, and re-synced the English common and playground mirrors that dev left stale. common, tutorials and watchlists have no gaps; 49 UI locale test files (519 tests) pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Every shipped language now has the full shared shell and page-tour copy, and redis-py's floor is 8.2.0 so local installs and CI run the same client major.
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
