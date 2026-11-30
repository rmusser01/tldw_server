---
id: TASK-15862
title: Render Workspace directory summaries before loading selected context
status: Done
labels:
- webui
- workspace
references:
- https://github.com/rmusser01/tldw_server/pull/3836
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the /workspaces follow-up to audit PR #3732 TASK-15723.211 for populated accounts, detail failures, archive and attention filters, and account changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 List rows and actions appear as soon as the list resolves and fetch bounded, on-demand context.
- [x] #2 Attention filtering, detail retry, local-only workspaces, refresh and ownership are verified.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: reproduce the 40-row delay, render list-authoritative summaries, guard lazy detail loads and verify mounted UI plus Workspace API tests. ADR required: no. The directory uses the existing list/context APIs and keeps ADR-007 and ADR-008 workspace ownership.
Verified 130 mounted manager, model, service and opening tests. The 40-row fixture showed 39 immediately available rows, one initial context request, and no archived read. A separate test covers filtered attention, denied detail retry, refresh, account replacement and late results. Workspace API and owner-boundary suites passed 87 cases in the SQLite-capable run. Three PostgreSQL cases use the official separate fixture. Scoped ESLint and git diff --check passed. Bandit found zero Python lines in the TypeScript scope.
The official PostgreSQL fixture skipped three ownership cases because its cluster was unreachable, including the rerun with local network access. Actual SQLite/FastAPI and mounted UI checks passed. Open follow-up PR #3836 targets dev.
The three earlier PostgreSQL skips are resolved. At 6fefe1c679, the repository PostgreSQL 18 CI service ran on loopback in a disposable Compose project. The standard pg_restricted_backend fixture created its own databases and restricted roles. With PostgreSQL required, the full workspace upsert ownership suite passed all six cases, including the three previously skipped checks. The fixture was removed after verification.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Workspace summaries and actions render from the list response. The selected row and explicit attention filter fetch only the details they need. Local entries, archive controls, scoped retry and refresh remain available. Implementation and regression tests are in PR #3836 for audit finding TASK-15723.211.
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
