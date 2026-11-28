---
id: TASK-15695
title: Remediate Watchlists UX review findings
status: In Progress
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
- [ ] #1 A failing source test is shown as a failure and never with raw placeholders
- [ ] #2 A run with at least one good source is partial, still briefs, and lists each source's outcome in the UI
- [ ] #3 Newest first follows publish date for both ISO and RFC-822 feeds
- [ ] #4 Selected Watchlist and tab survive reload and are shareable by URL
- [ ] #5 No horizontal page overflow at 1024, 1280, 1440 and 1920 px
- [ ] #6 All remaining P1 and P2 review findings are fixed or recorded with a reason
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. The partial run status changes the Watchlists run-status contract; a new ADR accompanies Stage 2. Plan: IMPLEMENTATION_PLAN_watchlists_ux_remediation.md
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
