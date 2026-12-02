---
id: TASK-45.44.13.14
title: Migrate the Notes server-unavailable banner
status: Done
labels:
- design-system
- webui
- extension
- product-state
references:
- TASK-45.44.13
- https://github.com/rmusser01/tldw_server/issues/1670
- Docs/Design/tldw_web_design_system_visual_qa_checklist.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue GitHub #1670 by replacing the local Notes server-unavailable banner with the shared RecoveryCallout. The notice explains that a temporary server outage still allows local drafting.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render the Notes outage notice through the shared degraded recovery state with a polite announcement.
- [x] #2 Cover outage visibility, localized draft-retention guidance, and permission-error separation.
- [x] #3 Clear exactly the Notes banner finding and verify the notice on the shared Notes route.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No ADR is required. This uses the existing visual recovery primitive for the Notes editor notice.
Verified against remote dev at 1ad009d2569e55c710789e6ea85f9b8ec1c7d88b. The #1670 path map went from 26 to 25 blockers. The repository-wide verifier still exits 1 with 96 other blockers and 28 stale entries.
All 264 focused Notes, offline drafting, and guard tests passed. TypeScript and scoped ESLint passed. Bandit found zero Python files in the checked scope. Review confirmed the translated copy, polite atomic status markup, and separate permission-error handling.
Captured the Notes outage banner before and after on the shared Notes route at 1440×900 and 390×844 in Chromium. The recovery card wraps on phone width with editor controls visible. The packaged Chrome extension showed the same notice during a local 503 response.
Pull request https://github.com/rmusser01/tldw_server/pull/3685
Independent review prompted a persistent polite status region for outage announcements. An integration regression checks the same node across a successful list load and a later network failure, with translated outage text and a separate quiet permission-error path. The offline drafting integration suite passed. No new ADR is needed for this existing accessibility pattern.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Notes editor uses the shared degraded recovery callout to explain that drafts stay on the device during a Notes server outage. The notice keeps its localized title and guidance and exposes a polite status.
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
