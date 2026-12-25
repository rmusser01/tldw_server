---
id: TASK-16336
title: 'GitHub #3132: Use shared typography in the Chat workbench header'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4689
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type and control scale to workbench views, count badges, and header actions. Give the view switcher room to wrap alongside the mobile Canvas return action.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 View labels, count badges, and the Canvas return action use the shared caption scale. Counts use tabular numerals.
- [x] #2 Compact desktop controls use 32 px targets and the mobile drawer keeps 44 px targets. Views and header actions fit the narrow drawer.
- [x] #3 Verify view selection, width switching, keyboard focus, and mobile Canvas return with synthetic fixture data.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-151 governs the adaptive Chat workbench and its existing panel interactions. The typography and layout update follows that decision. Base 7afe0a73fc93d020aaea2fb8e8a35a0a94ef4442.
The workbench header uses shared captions and tabular numerals for counts. Desktop controls use the compact 32 px scale. The mobile drawer keeps 44 px targets, and the Canvas return action moves below the views when the header needs more room.

The new Vitest assertions failed on the dev base. Chrome also reproduced undersized counts and tablet targets and the crowded Canvas layout before the update. All 14 focused tests and scoped ESLint passed after the change. Chrome fixture checks passed at 320 px, 700 px, and 1280 px in both themes. They exercised count contrast, a longer label, view selection, width switching, Escape, and Canvas return with focus restoration.

The UI type checker reports the same 32 diagnostics as the dev base. Bandit completed on the touched scope and reported zero Python lines. The requester waived the human change summary.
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
