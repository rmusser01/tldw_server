---
id: TASK-16772
title: Extend the shared list density trial to side panel Chat history (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared prototype covers both full-page clients but the extension side panel still uses fixed spacing. Exercise the same default-off trial there, including saved results, recent chats and open tabs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep current spacing and hide the control by default. Reuse the workspace toggle with the existing trial flag.
- [x] #2 Compact mode preserves the active tab, query, row actions and touch target sizes.
- [x] #3 Verify keyboard operation in the packaged side panel and document the trial without enabling rollout.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extend the existing default-off list density prototype to another Chat list, keeping state local and reusing the same feature flag.
Red confirmed the missing toggle with the trial enabled. In apps/packages/ui, vitest run --maxWorkers=1 Sidepanel/Chat/__tests__/Sidebar. chat-notes-color-classes.guard passed 122 tests. Packaged Chromium Compact rows check documented in the trial plan passed 1/1 at 320 px. Scoped UI TypeScript, shared hooks lint (7035 files), strict tsc, strict ratchet (37 files) and diff checks passed. Standalone extension spec compiler comparison found seven unchanged fixture diagnostics and none in the spec. No Python for Bandit. Native listening, device touch testing and participant feedback remain pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Extended the default-off Compact rows trial to side panel Chat history and exposed the active tab to assistive technology. Keyboard toggling preserves search, selection and focus.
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
