---
id: TASK-15947
title: Use shared typography in the Notes editor
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- Docs/ADR/098-advisory-ui-design-drift-reporting.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by migrating the Notes editor pane, header metadata, and save status from fixed small font sizes to shared caption and section-label tokens.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The editor uses the caption token for helper text, notices, badges, and metadata, and the label token for uppercase section headings.
- [x] #2 Representative editor text follows theme sizing and remains usable at a narrow viewport.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The Notes editor adopts existing typography tokens. The advisory design drift report in ADR-098 and CI policy are unaffected.
Verified on dev at 1a3fce33f0. The three targeted tests failed on their missing caption or label tokens before implementation. All 111 tests across 14 focused Notes suites passed afterward. Chromium checked visible save status, footer text, and Connections headings rendered by the real editor at 360 and 1024 px in both clients. Both sizes fit at default and enlarged theme typography. WebUI typechecking and the Impeccable typography scan passed. Shared UI typechecking reported the same 12 baseline diagnostics. Scoped ESLint matched the two inherited header warnings. The product-state verifier report matched clean dev exactly. Bandit scanned zero Python lines in the TypeScript scope. A prospective merge with the current head of PR #3700 was clean.
Pull request: https://github.com/rmusser01/tldw_server/pull/4041
Rebased #4041 onto 52085ad056. Applied the caption and label tokens to the moved Connections panel and task heading without restoring the old panel. Preserved the offline conflict color and flex layout of the task action controls. All 186 focused tests passed across 12 suites, including offline sync, tasks, graph navigation and composer controls. Shared ESLint reported no errors and four existing warnings. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced 29 fixed font sizes in the Notes editor pane, header, and save status. Helper text, notices, badges, and metadata use the shared caption token. Uppercase Connections headings use the shared section-label token.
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
