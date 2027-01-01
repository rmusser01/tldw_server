---
id: TASK-16340
title: 'GitHub #3132: Use shared typography in the Chat agent Live Run Bar'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4714
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type and control scale to live run status, the host badge, delivery controls, and the queued follow-ups warning. Keep long reasons readable at narrow composer widths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Live Run Bar and the context-change banner use shared captions and compact 28 px controls.
- [x] #2 Long context-change reasons and action groups fit the narrow composer. Keyboard focus is visible on each action.
- [x] #3 Verify delivery selection, hold and resume, stop, and context-change actions using mock handlers.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-140 governs agent run controls and context changes, and ADR-151 governs their Chat workbench placement. The presentation update follows those decisions. Base 7afe0a73fc93d020aaea2fb8e8a35a0a94ef4442.
The Live Run Bar and queued follow-ups warning use shared captions and 28 px controls. Long context reasons wrap in a narrow composer, and the actions have visible keyboard focus.

The new Vitest assertion and the 320 px Chrome fixture reproduced the typography and layout differences on the dev base. All 20 focused tests and scoped ESLint passed after the update. Chrome checks passed at 320 px and 760 px in both themes, plus the banner-only and inactive states. The fixture covered contrast, target sizes, keyboard focus, delivery selection, hold and resume, stop, and both context-change actions with mock handlers.

The UI type checker reports the same 32 diagnostic messages as the dev base. One pre-existing diagnostic in the shared test file moved two lines. Bandit completed on the touched scope and reported zero Python lines. The plan strip test patch from PR #4703 applies cleanly. The requester waived the human change summary.
Renumbered before publication because PR #4711 already uses TASK-16338.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
