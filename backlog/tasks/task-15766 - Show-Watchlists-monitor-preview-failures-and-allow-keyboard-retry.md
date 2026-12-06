---
id: TASK-15766
title: Show Watchlists monitor preview failures and allow keyboard retry
status: Done
labels:
- webui
- watchlists
- accessibility
references:
- TASK-15723.510
- TASK-15723.509
- TASK-13950.40.1
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A failed preview on /watchlists → Monitors currently renders the same no-data fallback as an absent response. Operators cannot distinguish a failed preview from a successful preview or retry without closing the dialog. Use the existing account- and monitor-scoped query for a visible, announced error and retry for the open monitor.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A rejected preview immediately exposes an accessible error with a keyboard-operable Retry. One retry issues one request for the same monitor with the existing limit 50 and per_source 10, and shows the returned candidates in the open dialog.
- [x] #2 A successful zero-candidate response displays all three zero counts. Earlier requests, failures and retries cannot replace the currently open monitor after close/reopen, and ordinary focus return remains available.
- [x] #3 Run the existing Watchlists accessibility and scale suites and exercise the monitor workflow on the native route. Record which related audit cases reproduce on current dev and their owners.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Audit TASK-15723.510, historic PR #3732. Base 99bb66c1ae. Red mounted reproduction rendered No preview data available, no accessible alert and no Retry, after rejecting the current preview request. Inspected all 123 current open PR file lists; no PR edits JobPreviewModal or supplies error recovery. The shared query migration 5c18215a52 already scopes list and preview reads. ADR assessment: this change uses the existing Watchlists query observer, accessible Alert and canonical Preview endpoint with no change to API, cache ownership or durable behavior. No new ADR. Plan: permanently test keyboard error/retry, empty and stale boundaries; implement scoped recovery; run Watchlists suites and Chromium.
Two permanent assertions failed before the fix: a rejected query exposed no alert and no Retry button. All 5 focus/preview tests now pass. Repository Watchlists accessibility passed 122/122 across 12 suites and scale passed 57/57 across 7. Native Next.js /watchlists Chromium passed 3/3, including keyboard Enter to retry once (job 71, limit 50 and per_source 10), Escape returning focus to the preview launcher, a late job 71 response after job 72 succeeded, and a 390px dark-mode keyboard workspace switch. Scoped TypeScript and diff checks passed. ESLint reports zero errors; seven pre-existing explicit-any warnings remain in the existing test harness. Bandit found zero Python lines in this TypeScript scope.
Independent 99bb66c1ae reconciliation: TASK-15723.316 retains B after late search success/error and after a page-two rejection; explicit Refresh reuses B/page 1. TASK-15723.508 retains B monitor and 21 total after A/page-2 success/error; retry and pending loading are scoped. TASK-15723.509 retains the second opening’s counts through old success/error and restores trigger focus. TASK-15723.511 disables stale rules during workspace change and sends only workspace B/84 plus rule B/82 after either earlier outcome. The migration in 5c18215a52 addressed each of these symptoms. The remaining 101-container and 101-rule catalogs under TASK-15723.506 and TASK-15723.507 are addressed separately in TASK-15767.
Submitted against dev in https://github.com/rmusser01/tldw_server/pull/3773. The original audit is PR #3732. The four Backlog format tests, canonical task check and unique-ID check passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The monitor preview now announces a failed request and exposes a keyboard-operable Retry that refetches the currently open monitor. Successful empty previews continue to display counts, and a superseded retry cannot replace the next monitor. The upstream request ownership controls and the normal desktop and mobile routes passed verification.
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
