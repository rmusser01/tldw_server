---
id: TASK-15805
title: Verify Guardian navigation and Repo2Txt translations from the shipping clients
status: Done
labels:
- webui
- testing
- localization
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The family guardrails parity test reads a historical mirror and can pass if a shipping route disconnects the wizard. The Repo2Txt locale test still fails from the WebUI workspace before reading any translation. Audited as TASK-15723.334 and .335.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A regression in either shipping family wizard route or the actual navigation capability, label or placement fails the focused test.
- [x] #2 Both test runners inspect the same tracked locale files. Removing a required translation names the locale and missing key.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The 22 existing tests passed in the shared UI project. The WebUI runner passed 21 and failed Repo2Txt on a cwd-relative missing locale directory. The Guardian locale fixture already uses its module path on dev. No open PR owned these three tests. Test ownership follows the existing routing and settings contracts.
Mounted the actual Next page and the lazy extension route with the real capability registry. The settings navigation assertion checks its shipped label, capability, section and placement. Repo2Txt uses a module-relative fixture and names the locale and key on failure. Independently disconnecting either client entry, moving the menu entry, or removing es.repo2txt.copy each produced the expected failing test. Both default client runners passed 22 focused cases; the shared run including the wizard passed 74. ESLint and scoped TypeScript passed. No Python files or new architecture decisions. No documentation changes required for these test corrections.
Submitted against dev in https://github.com/rmusser01/tldw_server/pull/3814. The repository’s pre-commit hooks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verified the shipping Guardian entries and made the Repo2Txt translation checks independent of the runner working directory. Four independent mutations demonstrated that the revised tests catch the original coverage gaps.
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
