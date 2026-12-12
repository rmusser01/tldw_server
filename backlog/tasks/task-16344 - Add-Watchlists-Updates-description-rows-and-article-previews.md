---
id: TASK-16344
title: Add Watchlists Updates description rows and article previews
status: Done
labels:
- watchlists
- webui
references:
- Docs/Design/Watchlists_Updates_Previews.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let readers control how much description text each Updates card displays and read a quick article preview in the updates list.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Updates has a persistent setting for two, three, four, or five description rows and defaults to two.
- [x] #2 Hovering or focusing an Updates article offers the whole available text up to 500 words without selecting or reviewing it.
- [x] #3 Reader regression tests cover the setting and preview behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This extends the existing Updates reader and its local display preferences using content already returned by the Watchlists items API.
Reserved the ID above the highest task in open pull requests.
Confirmed that the three regression tests fail on the original reader and pass with the Updates row setting and article preview.
Verification: 137 tests passed across the Updates reader and route suites. Touched-file ESLint, locale parity, and git diff checks passed. Bandit found no Python files in the touched UI scope. The shared UI typecheck reported errors in other files and no diagnostics in either touched TypeScript file.
PR https://github.com/rmusser01/tldw_server/pull/4772 targets dev. The dev-based reader and route suites passed 136 tests, accessibility passed 123, and scale passed 57. ESLint and diff checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Updates remembers a browser-local preference for two to five description rows. Hover and keyboard focus show up to 500 words of available article text or the feed summary, with Escape dismissal and independent reader selection. Documented both controls and added regression coverage.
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
