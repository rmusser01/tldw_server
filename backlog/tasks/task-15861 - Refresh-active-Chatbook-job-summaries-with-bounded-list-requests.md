---
id: TASK-15861
title: Refresh active Chatbook job summaries with bounded list requests
status: Done
labels:
- webui
- chatbooks
- performance
references:
- https://github.com/rmusser01/tldw_server/pull/3829
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve medium-priority TASK-15723.121 from PR #3732. The Chatbooks history currently reads status once per visible active export and import despite paginated owner lists already carrying the displayed fields. PR #3762 changes separate selective export allowlists and retains the individual status loop.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each timer round for five or fifty active jobs per kind fetches at most one export and import list respectively, with zero detail calls for collapsed rows.
- [x] #2 Terminal jobs stop the timer, OpenWebUI import completion refreshes its scope, and independent list failures or replaced requests do not erase usable rows or overwrite fresher state.
- [x] #3 Exercise the mounted Jobs UI, existing cancellation, removal, selected details and the two public Chatbooks aliases. Record exact counts and current scope.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: implementation uses the existing owner-scoped paginated jobs APIs and existing polling cadence. There is no new durable architecture rule. Verify red first, then reuse list summaries, preserve detail behavior and verify request counts/lifecycle before publishing.
Current dev c5549047dd and PR #3762 both used exports.map(getChatbookExportJob) and imports.map(getChatbookImportJob). All 171 open heads were searched by exact paths, including complete local diffs for 14 large PRs. The list endpoints already return status, progress, dates, warnings and errors and apply core Jobs state with a batched map_jobs lookup. No server or storage API change is needed.
Red/green verification: prior mounted five-per-kind run performed no timed overview list read. Final mounted coverage checks 5 and 50 per kind, independent failure/retry, cancellation, existing disclosure, OpenWebUI completion, manual-refresh reversal and route exit. All 52 relevant tests across 7 WebUI suites and all 21 existing backend job-list/response tests passed. Native Chromium on both shipped route aliases with controlled canonical summaries recorded four HTTP reads total per route: one initial and one timed export/import list, limit 50 offset 0, zero individual status calls, terminal controls visible and zero further reads in the next 5.5 seconds. Scoped ESLint reported zero errors and the same 50 existing warnings as dev. Full packages/ui typecheck reported only the two existing unrelated Watchlists fixture errors. Bandit is inapplicable to this TypeScript-only change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
PR #3829 refreshes the first 50 export and import summaries using two list calls per active polling round. A failed list retains its usable rows, stale responses cannot overwrite a newer refresh, and terminal jobs stop polling. Both Chromium routes observed two initial and two timed calls, zero individual status reads and zero further calls through the next interval. The 52 WebUI and 21 backend regression tests passed.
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
