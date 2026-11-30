---
id: TASK-15867
title: Reuse server capability discovery in operational WebUI pages
status: In Progress
labels:
- webui
- api-client
- performance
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
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Integrations and Scheduled Tasks share the existing admin discovery request. A compact, server-specific path and method index supports every page. A timed-out Scheduled Tasks view proceeds with its existing endpoint fallback while other readers can still use the response.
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
