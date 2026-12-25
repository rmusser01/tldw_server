---
id: TASK-45.44.13.18
title: Migrate shared Research Workspace source readiness labels
status: Done
labels:
- design-system
- frontend
- research-workspace
references:
- TASK-45.44.13
- https://github.com/rmusser01/tldw_server/issues/1670
- Docs/Design/tldw_web_design_system_visual_qa_checklist.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clear the two hardcoded Ready fallbacks in the shared Research Workspace sources pane. Use the design-system state registry for the summary and filter while retaining their translation keys.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the canonical Ready fallback in the shared source summary and Ready filter option.
- [x] #2 Retain translated copy and keep the Ready filter value, source querying, and processing behavior covered.
- [x] #3 Verify the two findings clear and record focused tests and representative route checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR is needed. This change uses the existing state registry for the two local label fallbacks.
Verified on remote dev 75cdce7a29. The missing-translation regression failed on the original literals. The final 88 focused tests passed, covering translated precedence, the Ready fallback in both locations, and the ready filter value. Shared UI typecheck, scoped ESLint, and diff checks passed. Bandit found zero Python files in the touched TypeScript scope. Independent review confirmed the translated case covers both labels.
The exact verifier inventory cleared both canonical Ready findings in SharedWorkspaceSourcesPane. Blocked findings dropped from 26 to 24 for #1670 and from 97 to 95 globally. The full command reports 95 blocked findings and 28 stale baseline entries.
Deterministic before and after shared-recipient flows passed on 1440×900 desktop and 390×844 mobile Chromium with a local health fixture. Both labels resolve to the same visible copy and layout with translations. Packaged Chrome at 1440×900 showed the Ready summary and filter and issued a GET with state=ready that hid a failed source. The extension fixture reported no uncaught page errors. The extension capture, fixture, and logs are local in /private/tmp/tldw-tracker-1670-next-ui.1Kmw2J.
Tracked in [PR #3697](https://github.com/rmusser01/tldw_server/pull/3697).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The shared Research Workspace source summary and Ready filter use the existing design-system fallback. Their translation keys keep priority, and the filter sends the ready query value.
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
