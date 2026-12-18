---
id: TASK-16773
title: Protect touch targets in side panel Chat history rows (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The workspace density trial raises row button height but leaves narrow actions and a small selection checkbox. Ensure Chat row actions remain usable at phone width.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Measure packaged Chromium row actions with coarse pointer emulation at 320 px.
- [x] #2 Keep 44 px touch targets for tab actions and selection without clipping the row or hiding its title.
- [x] #3 Verify compact and regular spacing and preserve keyboard and fine pointer behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply the existing coarse pointer touch size to row actions without changing storage, the workspace layout or trial rollout.
Packaged Playwright regression first measured 20 px instead of 44. Rebuilt with bun run build:chrome:prod and ran the Compact rows check in sidepanel-chat-reading.spec.ts as documented in the trial plan. 1/1 passed with keyboard and emulated touch at 320 px, including a touch on the checkbox label. In apps/packages/ui, vitest run --maxWorkers=1 Sidepanel/Chat/__tests__/Sidebar. chat-notes-color-classes.guard passed all 122 tests. Scoped UI TypeScript, shared hooks lint (7035 files), strict tsc, strict ratchet (37 files) and diff checks passed. Extension standalone TS comparison found seven unchanged fixture diagnostics and none in the spec. Physical touch testing and native listening remain pending. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give Chat history actions 44 px coarse pointer targets and extend the checkbox hit area without changing the visible icon sizes. Keep the active title visible in compact and regular rows.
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
