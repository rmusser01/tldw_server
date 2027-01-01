---
id: TASK-15867
title: Reuse server capability discovery in operational WebUI pages
status: Done
labels:
- webui
- api-client
- performance
references:
- https://github.com/rmusser01/tldw_server/pull/3835
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement WebUI audit finding TASK-15723.323. Integrations and Scheduled Tasks independently fetch the full schema in addition to Billing and Rate Limiting’s shared capability discovery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A healthy server supplies one shared schema read across the operational pages and switching servers performs fresh discovery.
- [x] #2 Preserve page-specific route interpretation, unavailable-schema fallbacks, and the scheduled-task caller timeout without cancelling other readers.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Audit source: TASK-15723.323 on PR #3732. ADR required: no. The change uses the existing server capability owner and does not change the public API or transport.
The two new page regressions each observed two GETs on dev. All 102 focused page and helper tests passed after sharing discovery. WebUI typecheck, scoped ESLint and git diff --check passed. Bandit cannot analyze TypeScript; no Python source changed. Scheduled Tasks keeps its 8-second wait and GET/POST result-mode checks.
Implementation PR #3835 targets dev. Chromium visited Billing, Rate Limiting, Personal Integrations and Scheduled Tasks on a disposable real FastAPI/Next stack and recorded one total OpenAPI GET. Rate Limiting and Scheduled Tasks returned 200; Personal Integrations correctly advertised unavailable. Billing overview independently returned 500 because the disposable SQLite profile lacks org_subscriptions. CI-impacted suites passed in both package environments: 608 shared UI tests and 628 WebUI tests. An initial concurrent WebUI run missed a cron validation message; all 50 ScheduledTasksPage cases and the complete 628-test WebUI rerun passed under the CI single-worker setting.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Integrations and Scheduled Tasks share the existing admin discovery request. A compact, server-specific path and method index supports every page. A timed-out Scheduled Tasks view proceeds with its existing endpoint fallback while other readers can still use the response.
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
