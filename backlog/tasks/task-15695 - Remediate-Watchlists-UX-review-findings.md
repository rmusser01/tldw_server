---
id: TASK-15695
title: Remediate Watchlists UX review findings
status: Done
labels:
- watchlists
- ux
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A live UX review of /watchlists on dev 75cdce7a29 found that setup, reading and briefing loops break: a dead feed passes its source test, one failing feed cancels the whole briefing, Newest first shows oldest first, reload loses the selected Watchlist, and create/edit controls sit in the Help dialog. Fix every P0, P1 and P2 finding. Plan: IMPLEMENTATION_PLAN_watchlists_ux_remediation.md
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failing source test is shown as a failure and never with raw placeholders
- [x] #2 A run with at least one good source is partial, still briefs, and lists each source's outcome in the UI
- [x] #3 Newest first follows publish date for both ISO and RFC-822 feeds
- [x] #4 Selected Watchlist and tab survive reload and are shareable by URL
- [x] #5 No horizontal page overflow at 1024, 1280, 1440 and 1920 px
- [x] #6 All remaining P1 and P2 review findings are fixed or recorded with a reason
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. The partial run status changes the Watchlists run-status contract; a new ADR accompanies Stage 2. Plan: IMPLEMENTATION_PLAN_watchlists_ux_remediation.md
Verification 2026-11-28: backend tests/Watchlists 801 passed (Postgres integration 6 passed); Watchlists UI suite plus i18n, utils, themes, routes, tutorials 3850 passed; test:watchlists help/a11y/scale/typecheck passed; extension watchlists.spec.ts 14 passed; web watchlists-items 3 passed; ESLint and Bandit (-ll) clean on touched code; remaining ruff findings in touched files pre-date the branch. Live re-walk on an isolated server at 1024, 1280, 1440, 1920 and 390 px, light and dark: no horizontal overflow, axe WCAG A/AA clean on all nine views. Known skips: in watchlists-demo-readiness.spec.ts two tests drive dialogs dev already removed (Add initial collection, Briefing pipeline builder), and the canonical test stops at the existing rule that audio needs a successful sample before activation; the ingest journey stops at the Notifications page object (ul.space-y-3). chat-document-processing.test.ts fails on Blob text and imports nothing changed here. New English copy is not translated outside the locale-contract subtrees; those fall back to English.
Late additions after re-checking the original report: English copy uses read/unread and collected throughout (watchlists-vocabulary-contract.test.ts), counts have singular forms, and publish dates stored before this change are converted when the Watchlists database is opened.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed every P0, P1 and P2 finding of the Watchlists UX review. Runs with one bad feed finish partial and still brief (ADR-109), source tests and statuses are truthful, Newest first follows publish date including rows stored before this change, place is kept in the URL, setup saves nothing until tested, the reader and feed actions are on screen, Overview has one attention list, and all nine views pass axe WCAG A/AA in both themes.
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
