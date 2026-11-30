---
id: TASK-15862
title: Render Workspace directory summaries before loading selected context
status: In Progress
labels:
- webui
- workspace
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
